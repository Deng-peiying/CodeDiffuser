import os
import random
import time

import cv2
import groundingdino
import matplotlib.pyplot as plt
import mcubes
import numpy as np
import open3d as o3d
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import trimesh
from groundingdino.util.inference import Model as GroundingDINOModel
from matplotlib import cm
from mobile_sam import SamPredictor, sam_model_registry
from PIL import Image
from pytorch3d.ops import sample_farthest_points
from XMem.dataset.range_transform import im_normalization
from XMem.inference.data.mask_mapper import MaskMapper
from XMem.inference.inference_core import InferenceCore
from XMem.model.network import XMem

from d3fields.utils.draw_utils import aggr_point_cloud_from_data, draw_keypoints
from d3fields.utils.grounded_sam import (
    ground_truth_segment,
    grounded_instance_sam_new_ver,
    grounded_instance_given_bbox,
)
from d3fields.utils.my_utils import bcolors, depth2fgpcd, fps_np

# from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# 将3D点投影到多个相机的2D图像平面
# Rt是相机的外参矩阵，K是相机的内参矩阵
def project_points_coords(pts, Rt, K):
    """
    :param pts:  [pn,3] 三维点坐标集合
    :param Rt:   [rfn,3,4] 相机外参矩阵集合
    :param K:    [rfn,3,3] 相机内参矩阵集合
    :return:
        coords:         [rfn,pn,2] 投影后的二维坐标
        invalid_mask:   [rfn,pn] 标记投影是否有效的掩码
        depth:          [rfn,pn,1] 投影点的深度值
    """
    pn = pts.shape[0]
    hpts = torch.cat([pts, torch.ones([pn, 1], device=pts.device, dtype=pts.dtype)], 1)
    srn = Rt.shape[0]
    KRt = K @ Rt  # rfn,3,4
    last_row = torch.zeros([srn, 1, 4], device=pts.device, dtype=pts.dtype)
    last_row[:, :, 3] = 1.0
    H = torch.cat([KRt, last_row], 1)  # rfn,4,4
    pts_cam = H[:, None, :, :] @ hpts[None, :, :, None]
    pts_cam = pts_cam[:, :, :3, 0]
    depth = pts_cam[:, :, 2:]
    invalid_mask = torch.abs(depth) < 1e-4
    depth[invalid_mask] = 1e-3
    pts_2d = pts_cam[:, :, :2] / depth
    return pts_2d, ~(invalid_mask[..., 0]), depth


# 在特征图上对指定点位置进行采样和插值获取特征
def interpolate_feats(
    feats,
    points,
    h=None,
    w=None,
    padding_mode="zeros",
    align_corners=False,
    inter_mode="bilinear",
):
    """
    :param feats:   b,f,h,w 特征图
    :param points:  b,n,2 要采样的点坐标
    :param h:       图像高度
    :param w:       图像宽度
    :param padding_mode: 边界填充模式
    :param align_corners: 是否对齐角落像素
    :param inter_mode: 插值模式
    :return: feats_inter: b,n,f 插值后的特征
    """
    b, _, ch, cw = feats.shape
    if h is None and w is None:
        h, w = ch, cw
    x_norm = points[:, :, 0] / (w - 1) * 2 - 1
    y_norm = points[:, :, 1] / (h - 1) * 2 - 1
    points_norm = torch.stack([x_norm, y_norm], -1).unsqueeze(1)  # [srn,1,n,2]
    feats_inter = F.grid_sample(
        feats,
        points_norm,
        mode=inter_mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    ).squeeze(2)  # srn,f,n
    feats_inter = feats_inter.permute(0, 2, 1)
    return feats_inter


# 创建初始网格，结果是一个二维张量，每行代表3D空间中的一个点
def create_init_grid(boundaries, step_size):
    x_lower, x_upper = boundaries["x_lower"], boundaries["x_upper"]
    y_lower, y_upper = boundaries["y_lower"], boundaries["y_upper"]
    z_lower, z_upper = boundaries["z_lower"], boundaries["z_upper"]
    x = torch.arange(x_lower, x_upper, step_size, dtype=torch.float32) + step_size / 2
    y = torch.arange(y_lower, y_upper, step_size, dtype=torch.float32) + step_size / 2
    z = torch.arange(z_lower, z_upper, step_size, dtype=torch.float32) + step_size / 2
    xx, yy, zz = torch.meshgrid(x, y, z)
    coords = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
    return coords, xx.shape

# 将实例掩码转换为one-hot编码
def instance2onehot(instance, N=None):
    # :param instance: [**dim] numpy array uint8, val from 0 to N-1
    # :return: [**dim, N] numpy array bool
    if N is None:
        N = instance.max() + 1
    if type(instance) is np.ndarray:
        assert instance.dtype == np.uint8
        out = np.zeros(instance.shape + (N,), dtype=bool)
        for i in range(N):
            out[..., i] = instance == i
    elif type(instance) is torch.Tensor:
        assert instance.dtype == torch.uint8
        # assert instance.min() == 0
        out = torch.zeros(
            instance.shape + (N,), dtype=torch.bool, device=instance.device
        )
        for i in range(N):
            out[..., i] = instance == i
    return out

# 将one-hot编码转换为实例掩码
def onehot2instance(one_hot_mask):
    # :param one_hot_mask: [**dim, N] numpy array float32 or bool (probalistic or not)
    # :return: [**dim] numpy array uint8, val from 0 to N-1
    if type(one_hot_mask) == np.ndarray:
        return np.argmax(one_hot_mask, axis=-1).astype(np.uint8)
    elif type(one_hot_mask) == torch.Tensor:
        return torch.argmax(one_hot_mask, dim=-1).to(dtype=torch.uint8)
    else:
        raise NotImplementedError

# 初始化低级内存管理函数，用于体素与点云之间的转换
def _init_low_level_memory(lower_bound, higher_bound, voxel_size, voxel_num):
    def pcd_to_voxel(pcds):
        if type(pcds) == list:
            pcds = np.array(pcds)
        # The pc is in numpy array with shape (..., 3)
        # The voxel is in numpy array with shape (..., 3)
        voxels = np.floor((pcds - lower_bound) / voxel_size).astype(np.int32)
        return voxels

    def voxel_to_pcd(voxels):
        if type(voxels) == list:
            voxels = np.array(voxels)
        # The voxel is in numpy array with shape (..., 3)
        # The pc is in numpy array with shape (..., 3)
        pcds = voxels * voxel_size + lower_bound
        return pcds

    def voxel_to_index(voxels):
        if type(voxels) == list:
            voxels = np.array(voxels)
        # The voxel is in numpy array with shape (..., 3)
        # The index is in numpy array with shape (...,)
        indexes = (
            voxels[..., 0] * voxel_num[1] * voxel_num[2]
            + voxels[..., 1] * voxel_num[2]
            + voxels[..., 2]
        )
        return indexes

    def index_to_voxel(indexes):
        if type(indexes) == list:
            indexes = np.array(indexes)
        # The index is in numpy array with shape (...,)
        # The voxel is in numpy array with shape (..., 3)
        voxels = np.zeros((indexes.shape + (3,)), dtype=np.int32)
        voxels[..., 2] = indexes % voxel_num[2]
        indexes = indexes // voxel_num[2]
        voxels[..., 1] = indexes % voxel_num[1]
        voxels[..., 0] = indexes // voxel_num[1]
        return voxels

    def pcd_to_index(pcds):
        # The pc is in numpy array with shape (..., 3)
        # The index is in numpy array with shape (...,)
        voxels = pcd_to_voxel(pcds)
        indexes = voxel_to_index(voxels)
        return indexes

    def index_to_pcd(indexes):
        # The index is in numpy array with shape (...,)
        # The pc is in numpy array with shape (..., 3)
        voxels = index_to_voxel(indexes)
        pcds = voxel_to_pcd(voxels)
        return pcds

    return (
        pcd_to_voxel,
        voxel_to_pcd,
        voxel_to_index,
        index_to_voxel,
        pcd_to_index,
        index_to_pcd,
    )

# 移除与点云接近的掩码区域
def rm_mask_close_to_pcd(depth, mask, pcd, K, pose):
    # 移除掩码中与已有点云距离过近的区域
    # 掩码位于相机坐标系，具有内参K和位姿pose
    # 点云位于世界坐标系
    # :param depth: (H, W) 深度图像
    # :param mask: (H, W) 掩码图像
    # :param pcd: (N, 3) 点云数据
    # :param K: (3, 3) 相机内参
    # :param pose: (4, 4) 位姿矩阵（世界->相机）
    # :return: 过滤后的掩码
    cam_params = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
    pcd_in_cam = depth2fgpcd(
        depth=depth, mask=mask, cam_params=cam_params, preserve_zero=True
    )
    pcd_in_world = (
        np.linalg.inv(pose)
        @ np.concatenate([pcd_in_cam, np.ones([pcd_in_cam.shape[0], 1])], axis=-1).T
    )  # [4, N]
    pcd_in_world = pcd_in_world[:3].T  # [N, 3]
    close_mask = (
        np.linalg.norm(pcd_in_world[:, None, :] - pcd[None, ...], axis=-1).min(axis=-1)
        < 0.02
    )
    mask_idx = np.where(mask)
    filter_mask_idx = (mask_idx[0][close_mask], mask_idx[1][close_mask])
    mask[filter_mask_idx] = False
    return mask


class Fusion:
    """融合多个视图信息的核心类，用于3D场景重建和特征融合"""
    def __init__(
        self, num_cam, feat_backbone="dinov2", device="cuda:0", dtype=torch.float32
    ):
        self.device = device
        self.dtype = dtype

        # 超参数：距离权重计算中的参数
        self.mu = 0.02

        # curr_obs_torch存储当前观测的张量数据：
        # - 'dino_feats': (K, patch_h, patch_w, feat_dim) DINO特征
        # - 'depth': (K, H, W) 深度图像
        # - 'pose': (K, 4, 4) 相机位姿
        # - 'K': (K, 3, 3) 相机内参
        self.curr_obs_torch = {}
        self.H = -1
        self.W = -1
        self.num_cam = num_cam

        # 初始化特征提取器
        self.feat_backbone = feat_backbone
        if self.feat_backbone == "dinov2":
            self.dinov2_feat_extractor = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vitl14"
            ).to(self.device)
        else:
            raise NotImplementedError
        self.dinov2_feat_extractor.eval() # 设置为评估模式
        self.dinov2_feat_extractor.to(dtype=self.dtype)

        # 加载Grounding DINO模型（用于目标检测与分割）
        curr_path = os.path.dirname(os.path.abspath(__file__))
        # config_file = os.path.join(
        #     groundingdino.__path__[0], "config/GroundingDINO_SwinT_OGC.py"
        # )
        # grounded_checkpoint = os.path.join(
        #     curr_path, "ckpts/groundingdino_swint_ogc.pth"
        # )
        config_file = os.path.join(
            groundingdino.__path__[0], "config/GroundingDINO_SwinB_cfg.py"
        )
        grounded_checkpoint = os.path.join(
            curr_path, "ckpts/groundingdino_swinb_cogcoor.pth"
        )
        if not os.path.exists(grounded_checkpoint):
            print("Downloading Grounding DINO model...")
            ckpts_dir = os.path.join(curr_path, "ckpts")
            os.system(f"mkdir -p {ckpts_dir}")
            os.system(
                "wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth"
            )
            os.system(f"mv groundingdino_swinb_cogcoor.pth {ckpts_dir}")
            # os.system(
            #     "wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
            # )
            # os.system(f"mv groundingdino_swint_ogc.pth {ckpts_dir}")
        # 加载SAM模型（用于分割） 因为VIT-H太大了，换成mobile-sam
        # sam_checkpoint = os.path.join(curr_path, "ckpts/sam_vit_h_4b8939.pth")
        # if not os.path.exists(sam_checkpoint):
        #     print("Downloading SAM model...")
        #     ckpts_dir = os.path.join(curr_path, "ckpts")
        #     os.system(f"mkdir -p {ckpts_dir}")
        #     os.system(
        #         "wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
        #     )
        #     os.system(f"mv sam_vit_h_4b8939.pth {ckpts_dir}")
        # self.ground_dino_model = GroundingDINOModel(
        #     config_file, grounded_checkpoint, device=self.device
        # )
        #
        # # 初始化SAM预测器
        # model_type = "vit_h"
        # # sam_checkpoint = "/home/yitong/diffusion/diffusion_policy_code/d3fields_dev/d3fields/ckpts/mobile_sam.pt"
        # mobile_sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        # mobile_sam.to(device=self.device)
        # mobile_sam.eval()
        # self.sam_model = SamPredictor(mobile_sam)
        sam_checkpoint = os.path.join(curr_path, "ckpts/mobile_sam.pt")
        if not os.path.exists(sam_checkpoint):
            raise FileNotFoundError(f"MobileSAM checkpoint not found: {sam_checkpoint}. "
                                    "请将 mobile_sam.pt 放到 d3fields/ckpts/ 下，或修改此路径。")
        self.ground_dino_model = GroundingDINOModel(
            config_file, grounded_checkpoint, device=self.device)
        model_type = "vit_t"  # MobileSAM 官方推荐的轻量模型
        mobile_sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        mobile_sam.to(device=self.device)
        mobile_sam.eval()
        self.sam_model = SamPredictor(mobile_sam)

        # 加载XMem模型（用于视频目标跟踪）
        XMem_path = os.path.join(curr_path, "XMem/saves/XMem.pth")
        print(XMem_path)
        if not os.path.exists(XMem_path):
            print("Downloading XMem model...")
            ckpts_dir = os.path.join(curr_path, "XMem/saves")
            os.system(f"mkdir -p {ckpts_dir}")
            os.system(
                "wget https://github.com/hkchengrex/XMem/releases/download/v1.0/XMem.pth --no-check-certificate"
            )
            os.system(f"mv XMem.pth {ckpts_dir}")
        # 加载XMem模型（用于视频目标跟踪）
        xmem_config = {
            "model": XMem_path,
            "disable_long_term": False,
            "enable_long_term": True,
            "max_mid_term_frames": 10,
            "min_mid_term_frames": 5,
            "max_long_term_elements": 10000,
            "num_prototypes": 128,
            "top_k": 30,
            "mem_every": 5,
            "deep_update_every": -1,
            "save_scores": False,
            "size": 480,
            "key_dim": 64,
            "value_dim": 512,
            "hidden_dim": 64,
            "enable_long_term_count_usage": True,
        }

        network = XMem(xmem_config, xmem_config["model"]).to(self.device).eval()
        model_weights = torch.load(xmem_config["model"])
        network.load_weights(model_weights, init_as_zero_if_needed=True)
        self.xmem_mapper = MaskMapper()
        # 加载XMem模型（用于视频目标跟踪）
        self.xmem_processors = [
            InferenceCore(network, config=xmem_config) for _ in range(self.num_cam)
        ]
        if xmem_config["size"] < 0:
            self.xmem_im_transform = T.Compose(
                [
                    T.ToTensor(),
                    im_normalization,
                ]
            )
            self.xmem_mask_transform = None
        else:
            self.xmem_im_transform = T.Compose(
                [
                    T.ToTensor(),
                    im_normalization,
                    T.Resize(
                        xmem_config["size"], interpolation=T.InterpolationMode.BILINEAR
                    ),
                ]
            )
            self.xmem_mask_transform = T.Compose(
                [
                    T.Resize(
                        xmem_config["size"], interpolation=T.InterpolationMode.NEAREST
                    ),
                ]
            )
        self.xmem_first_mask_loaded = False
        self.track_ids = [0]

        self.vis_mask = False
        self.use_plotly = True

        self.static_pts = None
        self.init_bbox = None
        self.attn_list = None
        self.exclude_camera = None
        self.env_pcd = None

    def eval(self, pts, return_names=["dino_feats", "mask"], return_inter=False):
        """
        评估3D点在场景中的属性
        :param pts: (N, 3) 世界坐标系中的三维点张量
        :param return_names: 需要返回的属性集合 {'dino_feats', 'mask'}
        :return: output: 包含评估结果的字典:
                 - 'dist': (N) 到表面的最近距离
                 - 'dino_feats': (N, f) 点的特征
                 - 'mask': (N, NQ) 点的掩码信息
                 - 'valid_mask': (N) 点是否有效的标记
        """
        try:
            assert len(self.curr_obs_torch) > 0
        except:
            print("Please call update() first!")
            exit()
        assert type(pts) == torch.Tensor
        assert len(pts.shape) == 2
        assert pts.shape[1] == 3

        # 将3D点投影到各相机像素坐标并获取深度
        pts_2d, valid_mask, pts_depth = project_points_coords(
            pts, self.curr_obs_torch["pose"], self.curr_obs_torch["K"]
        )
        pts_depth = pts_depth[..., 0]  # [rfn,pn]

        # 插值获取深度和特征
        inter_depth = interpolate_feats(
            self.curr_obs_torch["depth"].unsqueeze(1),
            pts_2d,
            h=self.H,
            w=self.W,
            padding_mode="zeros",
            align_corners=True,
            inter_mode="nearest",
        )[..., 0]  # [rfn,pn,1]
        # inter_normal = interpolate_feats(self.curr_obs_torch['normals'].permute(0,3,1,2),
        #                                  pts_2d,
        #                                 h = self.H,
        #                                 w = self.W,
        #                                 padding_mode='zeros',
        #                                 align_corners=True,
        #                                 inter_mode='bilinear') # [rfn,pn,3]

        # 计算到表面的距离
        dist = inter_depth - pts_depth  # [rfn,pn]
        dist_valid = (inter_depth > 0.0) & valid_mask & (dist > -self.mu)  # [rfn,pn]

        # 基于距离的权重计算（距离越近权重越高）
        dist_weight = torch.exp(
            torch.clamp(self.mu - torch.abs(dist), max=0) / self.mu
        )  # [rfn,pn]

        # # normal-based weight
        # fxfy = [torch.Tensor([self.curr_obs_torch['K'][i,0,0].item(), self.curr_obs_torch['K'][i,1,1].item()]) for i in range(self.num_cam)] # [rfn, 2]
        # fxfy = torch.stack(fxfy, dim=0).to(self.device) # [rfn, 2]
        # view_dir = pts_2d / fxfy[:, None, :] # [rfn,pn,2]
        # view_dir = torch.cat([view_dir, torch.ones_like(view_dir[...,0:1])], dim=-1) # [rfn,pn,3]
        # view_dir = view_dir / torch.norm(view_dir, dim=-1, keepdim=True) # [rfn,pn,3]
        # dist_weight = torch.abs(torch.sum(view_dir * inter_normal, dim=-1)) # [rfn,pn]
        # dist_weight = dist_weight * dist_valid.float() # [rfn,pn]

        dist = torch.clamp(dist, min=-self.mu, max=self.mu)  # [rfn,pn]

        # # weighted distance
        # dist = (dist * dist_weight).sum(0) / (dist_weight.sum(0) + 1e-6) # [pn]

        # valid-weighted distance
        dist = (dist * dist_valid.float()).sum(0) / (
            dist_valid.float().sum(0) + 1e-6
        )  # [pn]

        dist_all_invalid = dist_valid.float().sum(0) == 0  # [pn]
        dist[dist_all_invalid] = 1e3

        outputs = {"dist": dist, "valid_mask": ~dist_all_invalid}

        for k in return_names:
            inter_k = interpolate_feats(
                self.curr_obs_torch[k].permute(0, 3, 1, 2),
                pts_2d,
                h=self.H,
                w=self.W,
                padding_mode="zeros",
                align_corners=True,
                inter_mode="bilinear",
            )  # [rfn,pn,k_dim]

            # weighted sum
            # val = (inter_k * dist_weight.unsqueeze(-1)).sum(0) / (dist_weight.float().sum(0).unsqueeze(-1) + 1e-6) # [pn,k_dim]

            # # valid-weighted sum
            val = (
                inter_k * dist_valid.float().unsqueeze(-1) * dist_weight.unsqueeze(-1)
            ).sum(0) / (dist_valid.float().sum(0).unsqueeze(-1) + 1e-6)  # [pn,k_dim]
            val[dist_all_invalid] = 0.0

            outputs[k] = val
            if return_inter:
                outputs[k + "_inter"] = inter_k
            else:
                del inter_k

        return outputs
        

    def eval_dist_to_sel_feats(self, feats, obj_name):
        """
           计算点特征与特定物体选定特征的相似度热图
           Args:
               feats (torch.Tensor): [pn, f] 点特征
               obj_name (string): 物体名称
           Output:
               heatmap (torch.Tensor): [pn, sn] 热图（0到1），值越高表示特征越相似
        """
        if not hasattr(self, "sel_feats"):
            self.sel_feats_dict = {}

        # 首次加载特定物体的选定特征
        if obj_name not in self.sel_feats_dict:
            repo_dir = os.path.dirname(os.path.abspath(__file__))
            sel_feats_path = os.path.join(repo_dir, "sel_feats", f"{obj_name}.npy")
            sel_feats = np.load(sel_feats_path)
            sel_feats = torch.from_numpy(sel_feats).to(self.device, dtype=torch.float32)
            self.sel_feats_dict[obj_name] = sel_feats

        # read the selected features
        sel_feats = self.sel_feats_dict[obj_name]  # [sn, f]

        # # compute the distance
        # dist = torch.norm(feats[:, None, :] - sel_feats[None, ...], dim=-1) # [pn, sn]

        # # normalize the distance
        # heatmap = torch.exp(-dist * 0.1) # [pn, sn]

        # 计算余弦相似度（比欧氏距离更适合特征比较）
        heatmap = F.cosine_similarity(
            feats[:, None, :], sel_feats[None, ...], dim=-1
        )  # [pn, sn]
        heatmap[torch.isnan(heatmap)] = 0.0  # [pn, sn]
        heatmap = torch.clamp(heatmap, min=0.0, max=1.0)  # [pn, sn]

        return heatmap

    def eval_dist(self, pts):
        """
         评估3D点到表面的距离（不进行截断处理）
         用于抓取规划，不对深度进行惩罚
         :param pts: (N, 3) 世界坐标系中的三维点张量
         :return: output: 包含距离的字典:
                  - 'dist': (N) 到表面的距离
                  - 'valid_mask': (N) 点是否有效的标记
         """
        try:
            assert len(self.curr_obs_torch) > 0
        except:
            print("Please call update() first!")
            exit()
        assert type(pts) == torch.Tensor
        assert len(pts.shape) == 2
        assert pts.shape[1] == 3

        # transform pts to camera pixel coords and get the depth
        pts_2d, valid_mask, pts_depth = project_points_coords(
            pts, self.curr_obs_torch["pose"], self.curr_obs_torch["K"]
        )
        pts_depth = pts_depth[..., 0]  # [rfn,pn]

        # get interpolated depth and features
        inter_depth = interpolate_feats(
            self.curr_obs_torch["depth"].unsqueeze(1),
            pts_2d,
            h=self.H,
            w=self.W,
            padding_mode="zeros",
            align_corners=True,
            inter_mode="nearest",
        )[..., 0]  # [rfn,pn,1]

        # compute the distance to the closest point on the surface
        dist = inter_depth - pts_depth  # [rfn,pn]
        dist_valid = (inter_depth > 0.0) & valid_mask  # [rfn,pn]

        # valid-weighted distance
        dist = (dist * dist_valid.float()).sum(0) / (
            dist_valid.float().sum(0) + 1e-6
        )  # [pn]

        dist_all_invalid = dist_valid.float().sum(0) == 0  # [pn]

        outputs = {"dist": dist, "valid_mask": ~dist_all_invalid}

        return outputs

    def batch_eval(self, pts, return_names=["dino_feats", "mask"]):
        batch_pts = 2000
        outputs = {}
        for i in range(0, pts.shape[0], batch_pts):
            st_idx = i
            ed_idx = min(i + batch_pts, pts.shape[0])
            out = self.eval(pts[st_idx:ed_idx], return_names=return_names)
            for k in out:
                if k not in outputs:
                    outputs[k] = [out[k]]
                else:
                    outputs[k].append(out[k])

        # concat the outputs
        for k in outputs:
            if outputs[k][0] is not None:
                outputs[k] = torch.cat(outputs[k], dim=0)
            else:
                outputs[k] = None
        return outputs

    def extract_dinov2_features(self, imgs, params):
        """提取DINOv2特征"""
        K, H, W, _ = imgs.shape

        patch_h = params["patch_h"]
        patch_w = params["patch_w"]
        # feat_dim = 384 # vits14
        # feat_dim = 768 # vitb14
        feat_dim = 1024  # vitl14
        # feat_dim = 1536 # vitg14

        transform = T.Compose(
            [
                # T.GaussianBlur(9, sigma=(0.1, 2.0)),
                T.Resize((patch_h * 14, patch_w * 14)),
                T.CenterCrop((patch_h * 14, patch_w * 14)),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

        imgs_tensor = torch.zeros(
            (K, 3, patch_h * 14, patch_w * 14), device=self.device
        )
        for j in range(K):
            img = Image.fromarray(imgs[j])
            imgs_tensor[j] = transform(img)[:3]
        with torch.no_grad():
            features_dict = self.dinov2_feat_extractor.forward_features(
                imgs_tensor.to(dtype=self.dtype)
            )
            features = features_dict["x_norm_patchtokens"]
            features = features.reshape((K, patch_h, patch_w, feat_dim))
        return features

    def extract_features(self, imgs, params):
        """
        提取图像特征
        :param imgs (K, H, W, 3) 彩色图像数组
        :param params: 包含'patch_h', 'patch_w'的字典
        :return features: (K, patch_h, patch_w, feat_dim) 特征数组
        """
        if self.feat_backbone == "dinov2":
            return self.extract_dinov2_features(imgs, params)
        else:
            raise NotImplementedError

    def xmem_process(self, rgb, mask):
        """
        使用XMem跟踪掩码
        :param: rgb: (K, H, W, 3) 彩色图像
        :param: mask: 掩码或None
        :return: out_masks: (K, H, W) 跟踪后的掩码
        """
        with torch.no_grad():
            rgb_tensor = []
            for i in range(self.num_cam):
                rgb_tensor.append(
                    self.xmem_im_transform(rgb[i]).to(self.device, dtype=torch.float32)
                )
            rgb_tensor = torch.stack(rgb_tensor, dim=0)
            if self.xmem_mask_transform is not None and mask is not None:
                mask = self.xmem_mask_transform(mask).to(
                    self.device, dtype=torch.float32
                )

            if mask is not None and not self.xmem_first_mask_loaded:
                # converted_masks = []
                for i in range(self.num_cam):
                    _, labels = self.xmem_mapper.convert_mask(
                        mask[i].cpu().numpy(), exhaustive=True
                    )
                    # converted_masks.append(converted_mask)
                converted_masks = [
                    self.xmem_mapper.convert_mask(
                        mask[i].cpu().numpy(), exhaustive=True
                    )[0]
                    for i in range(self.num_cam)
                ]
                # # assume that labels for all views are the same
                # for labels in labels_list:
                #     assert labels == labels_list[0]
                converted_masks = torch.from_numpy(
                    np.stack(converted_masks, axis=0)
                ).to(self.device, dtype=torch.float32)
                for processor in self.xmem_processors:
                    processor.set_all_labels(list(self.xmem_mapper.remappings.values()))
                self.track_ids = [
                    0,
                ] + list(self.xmem_mapper.remappings.values())
            elif mask is not None and self.xmem_first_mask_loaded:
                converted_masks = instance2onehot(
                    mask.to(torch.uint8), len(self.track_ids)
                )
                converted_masks = converted_masks.permute(0, 3, 1, 2).to(
                    self.device, dtype=torch.float32
                )
                converted_masks = converted_masks[:, 1:]  # remove the background

            if not self.xmem_first_mask_loaded:
                if mask is not None:
                    self.xmem_first_mask_loaded = True
                else:
                    # no point to do anything without a mask
                    raise ValueError("No mask provided for the first frame")

            out_masks = torch.zeros((self.num_cam, self.H, self.W)).to(
                self.device, dtype=torch.uint8
            )
            for view_i, processor in enumerate(self.xmem_processors):
                prob = processor.step(
                    rgb_tensor[view_i],
                    converted_masks[view_i] if mask is not None else None,
                    self.track_ids[1:] if mask is not None else None,
                    end=False,
                )
                prob = F.interpolate(
                    prob.unsqueeze(1),
                    (self.H, self.W),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]

                out_mask = torch.argmax(prob, dim=0)
                out_mask = (out_mask.detach().cpu().numpy()).astype(np.uint8)
                out_mask = self.xmem_mapper.remap_index_mask(out_mask)
                # out_mask = instance2onehot(out_mask)
                out_masks[view_i] = torch.from_numpy(out_mask).to(
                    self.device, dtype=torch.uint8
                )
            out_masks = instance2onehot(out_masks, len(self.track_ids))
        return out_masks.to(self.device, dtype=self.dtype)

    def update(self, obs, update_dino=True):
        """
        更新当前观测数据
        :param obs: 包含以下键的字典:
                 - 'color': (K, H, W, 3) 彩色图像
                 - 'depth': (K, H, W) 深度图像
                 - 'pose': (K, 4, 4) 相机位姿
                 - 'K': (K, 3, 3) 相机内参
        :param update_dino: 是否更新DINO特征
        """
        self.num_cam = obs["color"].shape[0]
        color = obs["color"]
        params = {
            "patch_h": color.shape[1] // 10,
            "patch_w": color.shape[2] // 10,
        }
        if update_dino:
            features = self.extract_features(color, params)
            self.curr_obs_torch["dino_feats"] = features
        self.curr_obs_torch["color"] = color
        self.curr_obs_torch["color_tensor"] = (
            torch.from_numpy(color).to(self.device, dtype=self.dtype) / 255.0
        )
        self.curr_obs_torch["depth"] = torch.from_numpy(obs["depth"]).to(
            self.device, dtype=self.dtype
        )
        self.curr_obs_torch["pose"] = torch.from_numpy(obs["pose"]).to(
            self.device, dtype=self.dtype
        )
        self.curr_obs_torch["K"] = torch.from_numpy(obs["K"]).to(
            self.device, dtype=self.dtype
        )

        _, self.H, self.W = obs["depth"].shape

    def update_dino(self):
        """更新DINO特征（单独调用）"""
        color = self.curr_obs_torch["masked_color"]
        params = {
            "patch_h": color.shape[1] // 10,
            "patch_w": color.shape[2] // 10,
        }
        features = self.extract_features(color, params)
        self.curr_obs_torch["dino_feats"] = features

    def voxel_downsample(self, pcd, voxel_size):
        # :param pcd: [N,3] numpy array
        # :param voxel_size: float
        # :return: [M,3] numpy array
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pcd))
        pcd_down = pcd.voxel_down_sample(voxel_size)
        return np.asarray(pcd_down.points)

    def pcd_iou(self, pcd_1, pcd_2, threshold):
        # :param pcd_1 [N,3] numpy array
        # :param pcd_2 [M,3] numpy array
        # voxel downsample
        # voxel_size = threshold
        # pcd_1 = self.voxel_downsample(pcd_1, voxel_size)
        # pcd_2 = self.voxel_downsample(pcd_2, voxel_size)
        dist = np.linalg.norm(pcd_1[:, None] - pcd_2[None], axis=-1)  # [N,M]
        min_dist_from_1_to_2 = dist.min(axis=1)  # [N]
        min_idx_from_1_to_2 = dist.argmin(axis=1)  # [N]
        min_dist_from_2_to_1 = dist.min(axis=0)  # [M]
        min_idx_from_2_to_1 = dist.argmin(axis=0)  # [M]
        iou = (
            (min_dist_from_1_to_2 < threshold).sum()
            + (min_dist_from_2_to_1 < threshold).sum()
        ) / (pcd_1.shape[0] + pcd_2.shape[0])
        iou_1 = (min_dist_from_1_to_2 < threshold).sum() / pcd_1.shape[0]
        iou_2 = (min_dist_from_2_to_1 < threshold).sum() / pcd_2.shape[0]
        overlap_idx_1 = np.where(min_dist_from_1_to_2 < threshold)[0]
        overlap_idx_2 = np.where(min_dist_from_2_to_1 < threshold)[0]
        return (
            iou,
            iou_1,
            iou_2,
            overlap_idx_1,
            overlap_idx_2,
            min_idx_from_1_to_2,
            min_idx_from_2_to_1,
        )

    def merge_instances_from_new_view(self, instances_info, i, boundaries):
        """
         从新视图合并实例
         :param instances_info: 现有实例信息
         :param i: 当前视图索引
         :param boundaries: 场景边界
         :return: 更新后的实例信息
         """
        mask_label = self.curr_obs_torch["mask_label"][i]
        assert mask_label[0] == "background"
        for j, label in enumerate(mask_label):
            # if j == 0:
            #     continue
            pcd_i = self.extract_masked_pcd_in_views(
                [j], [i], boundaries, downsample=True
            )  # (N,3) in numpy array
            is_new_inst = True
            max_iou = 0
            max_iou_idx = -1
            for k, info in enumerate(instances_info):
                # Check 1: name matches
                if label != info["label"]:
                    continue

                # Check 2: compute iou
                pcd_inst = np.concatenate(
                    [info["pcd"][view_idx] for view_idx in info["pcd"].keys()], axis=0
                )
                iou, _, _, _, _, _, _ = self.pcd_iou(
                    pcd_i, pcd_inst, threshold=self.iou_threshold
                )
                if iou > max_iou:
                    max_iou = iou
                    max_iou_idx = k

            if max_iou > 0.25:
                is_new_inst = False

            # update instances_info
            if is_new_inst and (label != "background" or i == 0):
                conf = self.curr_obs_torch["mask_conf"][i][j]
                instances_info.append(
                    {
                        "label": label,
                        "pcd": {i: pcd_i},
                        "conf": {i: conf},
                        "idx": {i: j},
                    }
                )
            else:
                # Additional Check 1: whether this segmentation is already in the instance
                if i in instances_info[max_iou_idx]["pcd"].keys():
                    # choose the one with higher iou with other pcd
                    other_pcd_ls = [
                        instances_info[max_iou_idx]["pcd"][view_idx]
                        for view_idx in instances_info[max_iou_idx]["pcd"].keys()
                        if view_idx != i
                    ]
                    if len(other_pcd_ls) > 0:
                        other_pcd = np.concatenate(
                            [
                                instances_info[max_iou_idx]["pcd"][view_idx]
                                for view_idx in instances_info[max_iou_idx][
                                    "pcd"
                                ].keys()
                                if view_idx != i
                            ],
                            axis=0,
                        )
                        curr_iou = self.pcd_iou(
                            pcd_i, other_pcd, threshold=self.iou_threshold
                        )[0]
                        prev_pcd = instances_info[max_iou_idx]["pcd"][i]
                        prev_iou = self.pcd_iou(
                            pcd_i, prev_pcd, threshold=self.iou_threshold
                        )[0]
                        if curr_iou <= prev_iou:
                            continue

                conf = self.curr_obs_torch["mask_conf"][i][j]
                instances_info[max_iou_idx]["pcd"][i] = pcd_i
                instances_info[max_iou_idx]["conf"][i] = conf
                instances_info[max_iou_idx]["idx"][i] = j
        return instances_info

    def vox_idx_iou(self, vox_idx_1, vox_idx_2):
        """
        计算两个体素索引集合的IoU
        :param vox_idx_1: 第一个体素索引集合
        :param vox_idx_2: 第二个体素索引集合
        :return: IoU及相关指标
        """
        intersection = len(set(vox_idx_1).intersection(set(vox_idx_2)))
        union = len(set(vox_idx_1).union(set(vox_idx_2)))
        return intersection / union, len(vox_idx_1) / union, len(vox_idx_2) / union

    def merge_instances_from_new_view_vox_ver(
        self, instances_info, i, boundaries, merge_iou=0.25
    ):
        """
        基于体素索引的实例合并（新版本）
        :param instances_info: 现有实例信息
        :param i: 当前视图索引
        :param boundaries: 场景边界
        :param merge_iou: 合并的IoU阈值
        :return: 更新后的实例信息
        """
        mask_label = self.curr_obs_torch["mask_label"][i]
        # assert mask_label[0] == "background"
        for j, label in enumerate(mask_label):
            # if j == 0:
            #     continue
            pcd_i = self.extract_masked_pcd_in_views(
                [j], [i], boundaries
            )  # (N,3) in numpy array
            if pcd_i.shape[0] == 0:
                continue
            index_i = self.pcd_to_index(pcd_i)
            is_new_inst = True
            max_iou = 0
            max_iou_idx = -1
            for k, info in enumerate(instances_info):
                # Check 1: name matches
                if label != info["label"]:
                    continue

                # Check 2: compute iou
                vox_idx_inst = info["vox_idx"]
                iou = self.vox_idx_iou(index_i, vox_idx_inst)[0]
                if iou > max_iou:
                    max_iou = iou
                    max_iou_idx = k

            if max_iou > merge_iou:
                is_new_inst = False

            # update instances_info
            if is_new_inst and (label != "background" or i == 0):
                conf = self.curr_obs_torch["mask_conf"][i][j]
                conf_per_pt = {vox_i: [conf] for vox_i in index_i}
                instances_info.append(
                    {
                        "label": label,
                        #    'pcd': {i: pcd_i},
                        "vox_idx": index_i,
                        "conf_per_pt": conf_per_pt,
                        "idx": {i: j},
                    }
                )
            else:
                conf = self.curr_obs_torch["mask_conf"][i][j]
                instances_info[max_iou_idx]["vox_idx"] = np.unique(
                    np.concatenate([instances_info[max_iou_idx]["vox_idx"], index_i])
                )
                if i in instances_info[max_iou_idx]["idx"]:
                    new_vox_idx = set(index_i).difference(
                        set(instances_info[max_iou_idx]["vox_idx"])
                    )
                    update_idx = new_vox_idx
                else:
                    update_idx = set(index_i)
                for vox_i in update_idx:
                    if vox_i not in instances_info[max_iou_idx]["conf_per_pt"]:
                        instances_info[max_iou_idx]["conf_per_pt"][vox_i] = []
                    instances_info[max_iou_idx]["conf_per_pt"][vox_i].append(conf)
                instances_info[max_iou_idx]["idx"][i] = j
        return instances_info

    def del_partial_pcd(self, instance_info, pcd_idx):
        """
        删除实例点云中的部分点
        :param instance_info: 实例信息
        :param pcd_idx: 需要删除的点索引
        :return: 更新后的实例信息
        """
        start_idx = 0
        for view_idx in instance_info["pcd"].keys():
            end_idx = start_idx + instance_info["pcd"][view_idx].shape[0]
            pcd_idx_in_view = pcd_idx[
                np.logical_and(pcd_idx >= start_idx, pcd_idx < end_idx)
            ]
            pcd_idx_in_view -= start_idx
            instance_info["pcd"][view_idx] = np.delete(
                instance_info["pcd"][view_idx], pcd_idx_in_view, axis=0
            )
            start_idx = end_idx
        return instance_info

    def del_partial_vox_idx(self, instance_info, vox_idx):
        """
         删除实例中的部分体素索引
         :param instance_info: 实例信息
         :param vox_idx: 需要删除的体素索引
         :return: 更新后的实例信息
         """
        curr_vox_idx = set(instance_info["vox_idx"])
        for vox_i in vox_idx:
            if vox_i in instance_info["conf_per_pt"]:
                del instance_info["conf_per_pt"][vox_i]
            if vox_i in instance_info["vox_idx"]:
                curr_vox_idx.remove(vox_i)
        instance_info["vox_idx"] = np.array(list(curr_vox_idx))
        return instance_info


    def filter_instances(self, instances_info):
        """
        过滤实例（基于点云）
        :param instances_info: 实例信息列表
        :return: 过滤后的实例信息列表
        """
        to_delete = []

        # Filter 1: filter instances that have a large IoU with other instances
        for idx_i, instance_i in enumerate(instances_info):
            if idx_i in to_delete:
                continue
            for idx_j, instance_j in enumerate(instances_info):
                if idx_j <= idx_i:
                    continue
                if idx_j in to_delete:
                    continue

                pcd_i = np.concatenate(
                    [
                        instance_i["pcd"][view_idx]
                        for view_idx in instance_i["pcd"].keys()
                    ],
                    axis=0,
                )
                conf_per_pt_i = np.concatenate(
                    [
                        np.ones(instance_i["pcd"][view_idx].shape[0])
                        * instance_i["conf"][view_idx]
                        for view_idx in instance_i["pcd"].keys()
                    ]
                )
                pcd_j = np.concatenate(
                    [
                        instance_j["pcd"][view_idx]
                        for view_idx in instance_j["pcd"].keys()
                    ],
                    axis=0,
                )
                conf_per_pt_j = np.concatenate(
                    [
                        np.ones(instance_j["pcd"][view_idx].shape[0])
                        * instance_j["conf"][view_idx]
                        for view_idx in instance_j["pcd"].keys()
                    ]
                )
                (
                    iou,
                    iou_1,
                    iou_2,
                    overlap_idx_1,
                    overlap_idx_2,
                    min_idx_from_1_to_2,
                    min_idx_from_2_to_1,
                ) = self.pcd_iou(pcd_i, pcd_j, threshold=0.005)
                if iou > 0.25:
                    # we can only keep one
                    num_vis_view_i = len(instance_i["idx"])
                    num_vis_view_j = len(instance_j["idx"])
                    if num_vis_view_i > num_vis_view_j:
                        to_delete.append(idx_j)
                    elif num_vis_view_j > num_vis_view_i:
                        to_delete.append(idx_i)
                    else:
                        # # ver 1: delete the whole instance
                        # conf_i = np.mean([instance_i['conf'][view_idx] for view_idx in instance_i['conf'].keys()])
                        # conf_j = np.mean([instance_j['conf'][view_idx] for view_idx in instance_j['conf'].keys()])
                        # if conf_i > conf_j:
                        #     to_delete.append(idx_j)
                        # else:
                        #     to_delete.append(idx_i)

                        # ver 2: delete the point with less confidence
                        overlap_conf_1 = conf_per_pt_i[overlap_idx_1]
                        overlap_conf_2_corr_to_1 = conf_per_pt_j[
                            min_idx_from_1_to_2[overlap_idx_1]
                        ]
                        overlap_conf_2 = conf_per_pt_j[overlap_idx_2]
                        overlap_conf_1_corr_to_2 = conf_per_pt_i[
                            min_idx_from_2_to_1[overlap_idx_2]
                        ]
                        pcd_i_del_idx = overlap_idx_1[
                            overlap_conf_1 < overlap_conf_2_corr_to_1
                        ]
                        pcd_j_del_idx = overlap_idx_2[
                            overlap_conf_2 < overlap_conf_1_corr_to_2
                        ]

                        # remove points in instance_i
                        instance_i = self.del_partial_pcd(instance_i, pcd_i_del_idx)
                        instance_j = self.del_partial_pcd(instance_j, pcd_j_del_idx)

                # instance_i is a subset of instance_j
                elif iou_1 > 0.5:
                    # we may delete instance_i or remove overlapping points in instance_j
                    num_vis_view_i = len(instance_i["idx"])
                    num_vis_view_j = len(instance_j["idx"])
                    if (
                        instance_j["label"] == "background"
                        and num_vis_view_i < self.num_cam // 2
                    ) or (
                        instance_j["label"] != "background"
                        and num_vis_view_i < num_vis_view_j // 2
                    ):
                        # delete instance_i
                        to_delete.append(idx_i)
                    else:
                        # remove overlapping points in instance_j
                        instance_j = self.del_partial_pcd(instance_j, overlap_idx_2)

                # instance_j is a subset of instance_i
                elif iou_2 > 0.5:
                    # we may delete instance_j or remove overlapping points in instance_i
                    num_vis_view_i = len(instance_i["idx"])
                    num_vis_view_j = len(instance_j["idx"])
                    if (
                        instance_i["label"] == "background"
                        and num_vis_view_j < self.num_cam // 2
                    ) or (
                        instance_i["label"] != "background"
                        and num_vis_view_j < num_vis_view_i // 2
                    ):
                        # delete instance_j
                        to_delete.append(idx_j)
                    else:
                        # remove overlapping points in instance_i
                        instance_i = self.del_partial_pcd(instance_i, overlap_idx_1)

                # immediately put instance to delete if it is too small
                pcd_i = np.concatenate(
                    [
                        instance_i["pcd"][view_idx]
                        for view_idx in instance_i["pcd"].keys()
                    ],
                    axis=0,
                )
                if pcd_i.shape[0] < 10:
                    to_delete.append(idx_i)
                pcd_j = np.concatenate(
                    [
                        instance_j["pcd"][view_idx]
                        for view_idx in instance_j["pcd"].keys()
                    ],
                    axis=0,
                )
                if pcd_j.shape[0] < 10:
                    to_delete.append(idx_j)

        # 过滤2：过滤特定的背景实例
        for idx_i, instance_i in enumerate(instances_info):
            if idx_i in to_delete:
                continue
            bg_name_ls = ["table"]
            if instance_i["label"] in bg_name_ls:
                to_delete.append(idx_i)
                continue

        # 过滤3：过滤点太少的实例
        for idx_i, instance_i in enumerate(instances_info):
            if idx_i in to_delete:
                continue
            pcd_i = np.concatenate(
                [instance_i["pcd"][view_idx] for view_idx in instance_i["pcd"].keys()],
                axis=0,
            )
            if pcd_i.shape[0] < 10:
                to_delete.append(idx_i)
                continue
        # 按逆序删除实例（避免索引偏移）
        for idx in sorted(to_delete, reverse=True):
            del instances_info[idx]

        return instances_info

    def filter_instances_vox_ver(self, instances_info):
        """
        过滤实例（基于体素版本）
        :param instances_info: 实例信息列表
        :return: 过滤后的实例信息列表
        """
        to_delete = [] # 存储需要删除的实例索引

        # 存储需要删除的实例索引
        for idx_i, instance_i in enumerate(instances_info):
            if idx_i in to_delete:
                continue
            for idx_j, instance_j in enumerate(instances_info):
                if idx_j <= idx_i:
                    continue
                if idx_j in to_delete:
                    continue

                vox_idx_i = instance_i["vox_idx"]
                conf_per_pt_i = instance_i["conf_per_pt"]
                vox_idx_j = instance_j["vox_idx"]
                conf_per_pt_j = instance_j["conf_per_pt"]
                iou, iou_1, iou_2 = self.vox_idx_iou(vox_idx_i, vox_idx_j)
                if iou > 0.25 or iou_1 > 0.5 or iou_2 > 0.5:
                    # ver 2: delete the point with less views and less confidence
                    to_delete_i = []
                    for vox_i in conf_per_pt_i.keys():
                        # keep points that are not in vox_idx_j
                        if vox_i not in conf_per_pt_j:
                            continue
                        if len(conf_per_pt_i[vox_i]) < len(conf_per_pt_j[vox_i]):
                            to_delete_i.append(vox_i)
                        elif len(conf_per_pt_i[vox_i]) == len(conf_per_pt_j[vox_i]):
                            if np.mean(conf_per_pt_i[vox_i]) < np.mean(
                                conf_per_pt_j[vox_i]
                            ):
                                to_delete_i.append(vox_i)
                    to_delete_j = []
                    for vox_j in conf_per_pt_j.keys():
                        # keep points that are not in vox_idx_i
                        if vox_j not in conf_per_pt_i:
                            continue
                        if len(conf_per_pt_j[vox_j]) < len(conf_per_pt_i[vox_j]):
                            to_delete_j.append(vox_j)
                        elif len(conf_per_pt_j[vox_j]) == len(conf_per_pt_i[vox_j]):
                            if np.mean(conf_per_pt_j[vox_j]) < np.mean(
                                conf_per_pt_i[vox_j]
                            ):
                                to_delete_j.append(vox_j)

                    # remove points in instance_i
                    instance_i = self.del_partial_vox_idx(instance_i, to_delete_i)
                    instance_j = self.del_partial_vox_idx(instance_j, to_delete_j)

                # immediately put instance to delete if it is too small
                if len(instance_i["vox_idx"]) < 10:
                    to_delete.append(idx_i)
                if len(instance_j["vox_idx"]) < 10:
                    to_delete.append(idx_j)

        # 存储需要删除的实例索引
        for idx_i, instance_i in enumerate(instances_info):
            if idx_i in to_delete:
                continue
            bg_name_ls = ["table"]
            if instance_i["label"] in bg_name_ls:
                to_delete.append(idx_i)
                continue

        # 存储需要删除的实例索引
        for idx_i, instance_i in enumerate(instances_info):
            if idx_i in to_delete:
                continue
            if len(instance_i["vox_idx"]) < 10:
                to_delete.append(idx_i)
                continue

        for idx in sorted(list(np.unique(to_delete)), reverse=True):
            if idx == 0:
                continue
            del instances_info[idx]

        return instances_info

    def reorder_instances(self, instances_info, query_texts):
        """
        根据查询文本重新排序实例
        :param instances_info: 实例信息列表
        :param query_texts: 查询文本列表
        :return: 重新排序后的实例信息列表
        """
        new_instances_info = []
        for query_text in ["background"] + query_texts:
            for instance_info in instances_info:
                if instance_info["label"] == query_text:
                    new_instances_info.append(instance_info)
        return new_instances_info

    def swap_instance_mask(self, instances_info):
        """
        交换实例掩码，更新为合并后的掩码
        :param instances_info: 实例信息列表
        """
        self.curr_obs_torch["mask"] = torch.zeros(
            (self.num_cam, self.H, self.W), device=self.device, dtype=torch.uint8
        )
        for i in range(self.num_cam):
            new_mask = np.zeros_like(
                self.curr_obs_torch["mask_gs"][i][0], dtype=np.uint8
            )
            for inst_idx, instance_info in enumerate(instances_info):
                if i not in instance_info["idx"]:
                    continue
                mask_idx = instance_info["idx"][i]
                new_mask[self.curr_obs_torch["mask_gs"][i][mask_idx]] = inst_idx
            self.curr_obs_torch["mask"][i] = torch.from_numpy(new_mask).to(
                device=self.device, dtype=torch.uint8
            )

    def align_instance_mask_v3(
        self, queries, boundaries, expected_labels=None, voxel_size=0.02, merge_iou=0.25
    ):
        """
        对齐实例掩码版本3
        :param queries: 查询文本列表
        :param boundaries: 场景边界
        :param expected_labels: 预期的标签列表
        :param voxel_size: 体素大小
        :param merge_iou: 合并的IoU阈值
        """
        queries = ["battery"]
        self.iou_threshold = 0.005
        instances_info = []
        # 每个实例是一个字典，包含：
        # - 'label': 实例标签
        # - 'pcd': 从视图索引映射到点云的字典
        # - 'conf': 从视图索引映射到置信度的字典
        # - 'idx': 从视图索引映射到该视图中掩码索引的字典

        # 计算边界
        lower_bound = np.array(
            [boundaries["x_lower"], boundaries["y_lower"], boundaries["z_lower"]]
        )
        higher_bound = np.array(
            [boundaries["x_upper"], boundaries["y_upper"], boundaries["z_upper"]]
        )
        self.voxel_num = ((higher_bound - lower_bound) / voxel_size).astype(np.int32)
        (
            self.pcd_to_voxel,
            self.voxel_to_pcd,
            self.voxel_to_index,
            self.index_to_voxel,
            self.pcd_to_index,
            self.index_to_pcd,
        ) = _init_low_level_memory(
            lower_bound, higher_bound, voxel_size, voxel_num=self.voxel_num
        )
        for i in range(self.num_cam):
            instances_info = self.merge_instances_from_new_view_vox_ver(
                instances_info, i, boundaries, merge_iou=merge_iou
            )
        instances_info = self.filter_instances_vox_ver(instances_info)
        # TODO: add another function to adjust mask according to removed pcd
        instances_info = self.reorder_instances(instances_info, queries)

        if instances_info[0]["label"] != "background":
            instances_info.insert(
                0,
                {
                    "label": "background",
                    "vox_idx": np.array([], dtype=np.int32),
                    "conf_per_pt": {},
                    "idx": {},
                },
            )

        self.swap_instance_mask(instances_info)
        self.curr_obs_torch["consensus_mask_label"] = [
            instance_info["label"] for instance_info in instances_info
        ]
        # if (
        #     expected_labels is not None
        #     and self.curr_obs_torch["consensus_mask_label"] != expected_labels
        # ):
        print(
            f"{bcolors.OKGREEN}consensus mask label: ",
            self.curr_obs_torch["consensus_mask_label"],
            f"{bcolors.ENDC}",
        )

    def align_with_prev_mask(self, mask):
        """
       将新掩码与先前的掩码对齐
       :param new_mask: [num_cam, H, W, num_instance] 新检测到的掩码
       :return: 对齐后的掩码
       """
        out_mask = torch.zeros_like(mask).to(self.device, dtype=torch.bool)
        for cam_i in range(self.num_cam):
            for instance_i in range(len(self.track_ids)):
                mask_i = mask[cam_i, ..., instance_i]
                intersec_nums = (
                    mask_i[..., None]
                    & self.curr_obs_torch["mask"][cam_i].to(torch.bool)
                ).sum(dim=(0, 1))  # [num_instance]
                correct_label = intersec_nums.argmax()
                out_mask[cam_i, ..., correct_label] = mask_i
        out_mask = out_mask.to(self.device, dtype=torch.uint8)
        return out_mask

    def text_queries_for_inst_mask_no_track(
        self,
        queries,
        thresholds,
        boundaries,
        merge_all=False,
        expected_labels=None,
        robot_pcd=None,
        voxel_size=0.02,
        merge_iou=0.25,
    ):
        """
        基于文本查询获取实例掩码（不跟踪）
        :param queries: 查询文本列表
        :param thresholds: 阈值
        :param boundaries: 场景边界
        :param merge_all: 是否合并所有实例
        :param expected_labels: 预期标签
        :param robot_pcd: 机器人点云（用于过滤）
        :param voxel_size: 体素大小
        :param merge_iou: 合并的IoU阈值
        """
        if "color" not in self.curr_obs_torch:
            print("Please call update() first!")
            exit()

        masks = []
        labels = []
        mask_confs = []
        bboxs = []
        for i in range(self.num_cam):
            img = self.curr_obs_torch["color"][i]
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            mask, label, mask_conf, bbox = grounded_instance_sam_new_ver(
                img,
                queries,
                self.ground_dino_model,
                self.sam_model,
                thresholds,
                merge_all,
                device=self.device,
            )

            # filter out the mask close to robot_pcd
            if robot_pcd is not None:
                to_delete = []
                for inst_i in range(mask.shape[0]):
                    pose_i = (
                        self.curr_obs_torch["pose"][i].detach().cpu().numpy()
                    )  # [3,4]
                    pose_i = np.concatenate(
                        [pose_i, np.array([[0, 0, 0, 1]])], axis=0
                    )  # [4,4]
                    mask[inst_i] = rm_mask_close_to_pcd(
                        depth=self.curr_obs_torch["depth"][i].detach().cpu().numpy(),
                        mask=mask[inst_i],
                        pcd=robot_pcd,
                        K=self.curr_obs_torch["K"][i].detach().cpu().numpy(),
                        pose=pose_i,
                    )
                    if mask[inst_i].sum() < 10:
                        to_delete.append(inst_i)
                mask = np.delete(mask, to_delete, axis=0)
                for to_del_i in sorted(to_delete, reverse=True):
                    del label[to_del_i]
                mask_conf = np.delete(mask_conf, to_delete, axis=0)

            labels.append(label)
            masks.append(mask)
            mask_confs.append(mask_conf)
            bboxs.append(bbox)
        self.curr_obs_torch["mask_gs"] = masks  # list of [num_obj, H, W]
        self.curr_obs_torch["mask_label"] = labels  # [num_cam, ] list of list
        self.curr_obs_torch["mask_conf"] = mask_confs  # [num_cam, ] list of list
        self.curr_obs_torch["bbox"] = bboxs  # [num_cam, num_obj, 4]
        _, idx = np.unique(labels[0], return_index=True)
        self.curr_obs_torch["semantic_label"] = list(
            np.array(labels[0])[np.sort(idx)]
        )  # list of semantic label we have

        # align instance mask id to the first frame
        print(self.curr_obs_torch["mask_label"])

        if self.vis_mask:
            if self.use_plotly:
                for i in range(self.num_cam):
                    image = self.curr_obs_torch["color"][i]
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    label = self.curr_obs_torch["mask_label"][i][1:]
                    score = self.curr_obs_torch["mask_conf"][i][1:]
                    box = self.curr_obs_torch["bbox"][i]
                    mask = self.curr_obs_torch["mask_gs"][i][1:]
                    annotated_img = self.annotate_plotly(
                        image, label, score, box, mask, get_class_color_dict()
                    )
            else:
                plt.figure()
                for i in range(self.num_cam):
                    image = self.curr_obs_torch["color"][i]
                    label = self.curr_obs_torch["mask_label"][i][1:]
                    score = self.curr_obs_torch["mask_conf"][i][1:]
                    box = self.curr_obs_torch["bbox"][i]
                    mask = self.curr_obs_torch["mask_gs"][i][1:]
                    annotated_img = self.annotate_cv2(image, label, score, box, mask)
                    plt.subplot(1, self.num_cam, i + 1)
                    plt.imshow(annotated_img)
                    plt.axis("off")
                plt.show()

        self.align_instance_mask_v3(
            queries,
            boundaries,
            expected_labels,
            voxel_size=voxel_size,
            merge_iou=merge_iou,
        )
        self.curr_obs_torch["mask"] = instance2onehot(
            self.curr_obs_torch["mask"].to(torch.uint8),
            len(self.curr_obs_torch["consensus_mask_label"]),
        ).to(dtype=self.dtype)


    def bbox_for_inst_mask(
        self,
        bbox_list,
        boundaries,
        use_sam=False,
        expected_labels=None,
        voxel_size=0.02,
        merge_iou=0.25,
        pause=False,
        track=True,
    ):
        """
        基于边界框获取实例掩码
        :param bbox_list: 边界框列表
        :param boundaries: 场景边界
        :param use_sam: 是否使用SAM
        :param expected_labels: 预期标签
        :param voxel_size: 体素大小
        :param merge_iou: 合并的IoU阈值
        :param pause: 是否暂停
        :param track: 是否跟踪
        """
        self.vis_sam = False
        self.save_vis_sam = False
        if "color" not in self.curr_obs_torch:
            print("请先调用update()!")
            exit()

        if not self.xmem_first_mask_loaded:

            masks = []
            labels = []
            mask_confs = []
            bboxs = []

            for i in range(self.num_cam):
                mask, label, mask_conf, bbox = grounded_instance_given_bbox(
                    bbox_list[i],
                    self.curr_obs_torch["color"][i],
                    self.sam_model,
                )

                labels.append(label)
                masks.append(mask)
                mask_confs.append(mask_conf)
                bboxs.append(bbox)
            self.curr_obs_torch["mask_gs"] = masks  # [num_cam, num_obj, H, W]
            self.curr_obs_torch["mask_label"] = labels  # [num_cam, ] list of list
            self.curr_obs_torch["mask_conf"] = mask_confs  # [num_cam, ] list of list
            self.curr_obs_torch["bbox"] = bboxs  # [num_cam, num_obj, 4]
            _, idx = np.unique(labels[0], return_index=True)
            self.curr_obs_torch["semantic_label"] = list(
                np.array(labels[0])[np.sort(idx)]
            )  # list of semantic label we have

            # # align instance mask id to the first frame
            # print(self.curr_obs_torch["mask_label"])

            if self.vis_sam or self.save_vis_sam:
                for i in range(self.num_cam):
                    image = self.curr_obs_torch["color"][i]
                    label = self.curr_obs_torch["mask_label"][i][1:]
                    score = self.curr_obs_torch["mask_conf"][i][1:]
                    box = self.curr_obs_torch["bbox"][i]
                    mask = self.curr_obs_torch["mask_gs"][i][1:]
                    self.annotate_plotly(
                        image, label, score, box, mask, get_class_color_dict(), i
                    )
            # self.align_instance_mask_v3(
            #     ["inst_0", "inst_1", "inst_2", "inst_3", "inst_4", "inst_5", "inst_6"],
            #     boundaries,
            #     expected_labels,
            #     voxel_size=voxel_size,
            #     merge_iou=merge_iou,
            # )
            self.curr_obs_torch["consensus_mask_label"] = labels[0]
            self.curr_obs_torch["mask"] = (
                torch.from_numpy(np.stack(masks)).to(self.device).permute(0, 2, 3, 1)
            )
            self.curr_obs_torch["mask"] = onehot2instance(
                self.curr_obs_torch["mask"].to(torch.uint8)
            )
            if track:
                self.curr_obs_torch["mask"] = self.xmem_process(
                    self.curr_obs_torch["color"], self.curr_obs_torch["mask"]
                ).to(dtype=self.dtype)
            else:
                self.curr_obs_torch["mask"] = instance2onehot(
                    self.curr_obs_torch["mask"].to(torch.uint8),
                    len(self.curr_obs_torch["consensus_mask_label"]),
                ).to(dtype=self.dtype)

        elif self.xmem_first_mask_loaded and not use_sam:
            self.curr_obs_torch["mask"] = self.xmem_process(
                self.curr_obs_torch["color"], None
            )  # [num_cam, H, W, num_instance]
            self.curr_obs_torch["mask"] = self.curr_obs_torch["mask"].to(
                dtype=self.dtype
            )
        else:
            raise NotImplementedError
        
        if False:
            if self.vis_xmem or self.save_vis_xmem:
                annotated_img = []
                for i in range(self.num_cam):
                    image = self.curr_obs_torch["color"][i]
                    # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    label = self.curr_obs_torch["consensus_mask_label"][1:]
                    mask = (
                        self.curr_obs_torch["mask"][i].detach().cpu().numpy().astype(bool)
                    )
                    mask = np.moveaxis(mask, -1, 0)[1:]
                    annotated_img.append(
                        self.annotate_cv2(image, mask, label, get_class_color_dict())
                    )
                annotated_img = np.concatenate(annotated_img, axis=1)

                if self.vis_xmem:
                    cv2.imshow("XMem", annotated_img)

                    if cv2.waitKey(1) == 32:
                        pause = not pause
                    if pause:
                        cv2.waitKey(0)

                if self.save_vis_xmem:
                    assert hasattr(self, "video_recorder")
                    assert type(self.save_dir) is str
                    save_path = os.path.join(
                        self.save_dir, "visualization", f"{self.save_idx}"
                    )
                    if not os.path.exists(save_path):
                        os.makedirs(save_path)
                    if not self.video_recorder.is_ready():
                        self.video_recorder.start(os.path.join(save_path, "vis_xmem.mp4"))
                    self.video_recorder.write_frame(annotated_img)

    def text_queries_for_inst_mask(
        self,
        queries,
        env_position,
        thresholds,
        boundaries,
        use_sam=False,
        merge_all=False,
        expected_labels=None,
        robot_pcd=None,
        voxel_size=0.02,
        merge_iou=0.25,
    ):
        if "color" not in self.curr_obs_torch:
            print("Please call update() first!")
            exit()

        if not self.xmem_first_mask_loaded:
            masks = []
            labels = []
            mask_confs = []
            bboxs = []
            for i in range(self.num_cam):
                # mask_1, label_1, mask_conf_1, bbox_1 = grounded_instance_sam_new_ver(
                #     self.curr_obs_torch["color"][i],
                #     queries,
                #     # exclude_queries,
                #     self.ground_dino_model,
                #     self.sam_model,
                #     thresholds,
                #     merge_all,
                #     device=self.device,
                # )
                mask_2, label_2, mask_conf_2, bbox_2 = ground_truth_segment(
                    image=self.curr_obs_torch["color"][i],
                    env_config=env_position,
                    obs=self.curr_obs_torch,
                    cam_idx=i,
                    sam_model=self.sam_model,
                )
                # mask = np.concatenate([mask_1, mask_2],axis=0)
                # label = label_1 + label_2
                # mask_conf = np.concatenate([mask_conf_1, mask_conf_2],axis=0)
                # bbox = np.concatenate([bbox_1, bbox_2],axis=0)
                mask = mask_2
                label = label_2
                mask_conf = mask_conf_2
                bbox = bbox_2

                # filter out the mask close to robot_pcd
                if robot_pcd is not None:
                    to_delete = []
                    for inst_i in range(mask.shape[0]):
                        pose_i = (
                            self.curr_obs_torch["pose"][i].detach().cpu().numpy()
                        )  # [3,4]
                        pose_i = np.concatenate(
                            [pose_i, np.array([[0, 0, 0, 1]])], axis=0
                        )  # [4,4]
                        mask[inst_i] = rm_mask_close_to_pcd(
                            depth=self.curr_obs_torch["depth"][i]
                            .detach()
                            .cpu()
                            .numpy(),
                            mask=mask[inst_i],
                            pcd=robot_pcd,
                            K=self.curr_obs_torch["K"][i].detach().cpu().numpy(),
                            pose=pose_i,
                        )
                        if mask[inst_i].sum() < 10:
                            to_delete.append(inst_i)
                    mask = np.delete(mask, to_delete, axis=0)
                    for to_del_i in sorted(to_delete, reverse=True):
                        del label[to_del_i]
                    mask_conf = np.delete(mask_conf, to_delete, axis=0)

                labels.append(label)
                masks.append(mask)
                mask_confs.append(mask_conf)
                bboxs.append(bbox)
            self.curr_obs_torch["mask_gs"] = masks  # [num_cam, num_obj, H, W]
            self.curr_obs_torch["mask_label"] = labels  # [num_cam, ] list of list
            self.curr_obs_torch["mask_conf"] = mask_confs  # [num_cam, ] list of list
            self.curr_obs_torch["bbox"] = bboxs  # [num_cam, num_obj, 4]
            _, idx = np.unique(labels[0], return_index=True)
            self.curr_obs_torch["semantic_label"] = list(
                np.array(labels[0])[np.sort(idx)]
            )  # list of semantic label we have

            # align instance mask id to the first frame
            print(self.curr_obs_torch["mask_label"])

            if self.vis_mask:
                if self.use_plotly:
                    for i in range(self.num_cam):
                        image = self.curr_obs_torch["color"][i]
                        label = self.curr_obs_torch["mask_label"][i][1:]
                        score = self.curr_obs_torch["mask_conf"][i][1:]
                        box = self.curr_obs_torch["bbox"][i]
                        mask = self.curr_obs_torch["mask_gs"][i][1:]
                        annotated_img = self.annotate_plotly(
                            image, label, score, box, mask, get_class_color_dict()
                        )
                else:
                    plt.figure()
                    for i in range(self.num_cam):
                        image = self.curr_obs_torch["color"][i]
                        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                        label = self.curr_obs_torch["mask_label"][i][1:]
                        score = self.curr_obs_torch["mask_conf"][i][1:]
                        box = self.curr_obs_torch["bbox"][i]
                        mask = self.curr_obs_torch["mask_gs"][i][1:]
                        annotated_img = self.annotate_cv2(
                            image, label, score, box, mask
                        )
                        plt.subplot(1, self.num_cam, i + 1)
                        plt.imshow(annotated_img)
                        plt.axis("off")
                    plt.show()

            self.align_instance_mask_v3(
                queries,
                boundaries,
                expected_labels,
                voxel_size=voxel_size,
                merge_iou=merge_iou,
            )
            self.curr_obs_torch["mask"] = self.xmem_process(
                self.curr_obs_torch["color"], self.curr_obs_torch["mask"]
            ).to(dtype=self.dtype)
        elif self.xmem_first_mask_loaded and not use_sam:
            self.curr_obs_torch["mask"] = self.xmem_process(
                self.curr_obs_torch["color"], None
            )  # [num_cam, H, W, num_instance]
            self.curr_obs_torch["mask"] = self.curr_obs_torch["mask"].to(
                dtype=self.dtype
            )
        else:
            raise NotImplementedError

    def crop_image(self, label, t):
        masked_img_list = list()
        for i in range(self.num_cam):
            rgb_img = self.curr_obs_torch["color"][i]
            mask_gs_full = self.curr_obs_torch["mask"][i].cpu().numpy()
            mask_label_full = self.curr_obs_torch["mask_label"][i]
            sel_idx = mask_label_full.index(label)
            mask_gs_sel = mask_gs_full[..., sel_idx]
            masked_img = rgb_img * mask_gs_sel[:, :, None]
            masked_img_list.append(masked_img[None, ...])
        masked_img_list = np.concatenate(masked_img_list, axis=0)
        self.curr_obs_torch["masked_color"] = masked_img_list.astype(np.uint8)
        np.save(f"/root/lyt/test_mask/test_masked_img_{t}.npy", masked_img_list)

    def annotate_cv2(self, image, label, score, box, mask):
        # Iterate over detections and add bounding boxes and masks
        num_obj = len(label)
        for i in range(num_obj):
            if label[i] == "table":
                continue
            # Sample a random color for each detection
            color = np.random.randint(0, 256, size=3)
            # Draw bounding box
            xmin, ymin, xmax, ymax = [round(bbox) for bbox in box[i]]
            cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color.tolist(), 2)
            cv2.putText(
                image,
                f"{label[i]}: {score[i]:.2f}",
                (xmin, ymin - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color.tolist(),
                2,
            )

            # If mask is available, apply it
            if mask is not None:
                # Convert mask to uint8
                mask_uint8 = (mask[i] * 255).astype(np.uint8)
                contours, _ = cv2.findContours(
                    mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(image, contours, -1, color.tolist(), 2)

        return image

    def annotate_plotly(self, image, label, score, box, mask, class_color_dict=None):
        # If class_colors is not provided, generate random colors for each class
        num_obj = len(label)
        if class_color_dict is None:
            colors = random_named_css_colors(num_obj)
        else:
            colors = {}
            for i in range(num_obj):
                if label[i] == "table":
                    continue
                if label[i] not in class_color_dict:
                    raise ValueError(f"Class {label[i]} not found in class_color_dict")
                colors[i] = class_color_dict[label[i]]

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        fig = px.imshow(image)

        # Add bounding boxes
        shapes = []
        annotations = []
        for i in range(num_obj):
            if label[i] == "table":
                continue
            polygon = mask_to_polygon(mask[i])

            fig.add_trace(
                go.Scatter(
                    x=[point[0] for point in polygon] + [polygon[0][0]],
                    y=[point[1] for point in polygon] + [polygon[0][1]],
                    mode="lines",
                    line=dict(color=colors[i], width=2),
                    fill="toself",
                    name=f"{label[i]}: {score[i]:.2f}",
                )
            )

            xmin, ymin, xmax, ymax = [round(bbox) for bbox in box[i]]
            shape = [
                dict(
                    type="rect",
                    xref="x",
                    yref="y",
                    x0=xmin,
                    y0=ymin,
                    x1=xmax,
                    y1=ymax,
                    line=dict(color=colors[i]),
                )
            ]
            annotation = [
                dict(
                    x=(xmin + xmax) // 2,
                    y=(ymin + ymax) // 2,
                    xref="x",
                    yref="y",
                    text=f"{label[i]}: {score[i]:.2f}",
                )
            ]

            shapes.append(shape)
            annotations.append(annotation)

        # Update layout
        button_shapes = [dict(label="None", method="relayout", args=["shapes", []])]
        button_shapes = button_shapes + [
            dict(
                label=f"Detection {idx + 1}", method="relayout", args=["shapes", shape]
            )
            for idx, shape in enumerate(shapes)
        ]
        button_shapes = button_shapes + [
            dict(label="All", method="relayout", args=["shapes", sum(shapes, [])])
        ]

        fig.update_layout(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            showlegend=True,
            updatemenus=[dict(type="buttons", direction="up", buttons=button_shapes)],
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
            ),
        )

        # Show plot
        fig.show()

    def get_inst_num(self):
        # NOTE: including the background
        return len(self.curr_obs_torch["consensus_mask_label"])

    def get_mask_idx_dict(self):
        # NOTE: excluding the background
        mask_idx_list = list(range(len(self.curr_obs_torch["consensus_mask_label"])))
        mask_idx_dict = {}
        for idx, item in enumerate(self.curr_obs_torch["consensus_mask_label"]):
            if item not in mask_idx_dict:
                mask_idx_dict[item] = [idx]
            else:
                mask_idx_dict[item].append(idx)
        if "background" in mask_idx_dict:
            for idx in mask_idx_dict["background"]:
                mask_idx_list.pop(idx)
            mask_idx_dict.pop("background")
        return mask_idx_list, mask_idx_dict

    def get_mask(self, label):
        mask_label = self.curr_obs_torch["mask_label"]
        mask = self.curr_obs_torch["mask"].cpu().numpy()
        mask_list = []
        for cam_idx in range(len(mask_label)):
            
            mask_label_per_view = mask_label[cam_idx]
            inst_idx = mask_label_per_view.index(label)
            mask_list.append(mask[cam_idx,...,inst_idx][None, ..., None])
        
        tgt_mask = np.concatenate(mask_list, axis=0)
        return tgt_mask

    def project_pcd_to_mask(self, pcd, pose, K):
        """
        将3D点云投影到图像平面生成掩码
        参数:
            pcd: 3D点云 [N, 3]
            pose: 相机位姿 [相机数, 4, 4]
            K: 相机内参 [相机数, 3, 3]
        返回:
            masks: 投影生成的掩码 [相机数, 高, 宽, 1]
        """
        num_views = pose.shape[0]
        masks = []

        H, W = 480, 640
        for i in range(num_views):
            R = pose[i, :, :3]  
            t = pose[i, :, 3]
            pcd_homogeneous = np.hstack([pcd, np.ones((pcd.shape[0], 1))]) 
            pcd_camera = np.dot(R, pcd_homogeneous[:, :-1].T) + t[:, np.newaxis]  
            p_pixel_hom = np.dot(K[i], pcd_camera)
            
            p_pixel = p_pixel_hom[:2] / p_pixel_hom[2] 
            u = np.round(p_pixel[0]).astype(int)
            v = np.round(p_pixel[1]).astype(int)

            mask = np.zeros((H, W), dtype=np.uint8)

            u = np.clip(u, 0, W-1)
            v = np.clip(v, 0, H-1)

            valid = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            mask[v[valid], u[valid]] = 1 
            mask = self.dilate_mask(mask, 4)

            masks.append(mask)

        return np.array(masks)[...,None]

    def dilate_mask(self,mask, threshold_distance):
        """
        根据实例索引提取掩码对应的3D点云
        参数:
            inst_idx_ls: 实例索引列表
            boundaries: 3D空间边界（可选）
        返回:
            pcd: 提取的点云 [N, 3]
        """
        from scipy.ndimage import distance_transform_edt
        distance = distance_transform_edt(mask == 0) 
        dilated_mask = (distance <= threshold_distance).astype(np.uint8)

        return dilated_mask


    def extract_masked_pcd(self, inst_idx_ls, boundaries=None):
        """
        从指定视图中提取掩码对应的3D点云
        参数:
            inst_idx_ls: 实例索引列表
            view_idx_ls: 视图索引列表（仅支持单视图）
            boundaries: 3D空间边界
            downsample: 是否下采样
        返回:
            pcd: 提取的点云 [N, 3]
        """
        # 提取指定视图的图像、深度和掩码
        color = self.curr_obs_torch["color"]
        depth = self.curr_obs_torch["depth"].detach().cpu().numpy()
        mask = self.curr_obs_torch["mask"].detach().cpu().numpy()
        sel_mask = np.zeros(mask.shape[:3]).astype(bool)
        for inst_idx in inst_idx_ls:
            sel_mask = sel_mask | mask[..., inst_idx].astype(bool)
        for i in range(self.num_cam):
            sel_mask[i] = (
                cv2.erode(
                    (sel_mask[i] * 255).astype(np.uint8),
                    np.ones([2, 2], np.uint8),
                    iterations=1,
                )
                / 255
            ).astype(bool)
        K = self.curr_obs_torch["K"].detach().cpu().numpy()
        pose = self.curr_obs_torch["pose"].detach().cpu().numpy()  # [num_cam, 3, 4]
        pad = np.tile(np.array([[[0, 0, 0, 1]]]), [pose.shape[0], 1, 1])
        pose = np.concatenate([pose, pad], axis=1)
        pcd, _ = aggr_point_cloud_from_data(
            color,
            depth,
            K,
            pose,
            downsample=False,
            masks=sel_mask,
            out_o3d=False,
            boundaries=boundaries,
        )
        return pcd

    def extract_masked_pcd_in_views(
        self, inst_idx_ls, view_idx_ls, boundaries, downsample=True
    ):
        """
       提取指定边界框内的点云（可排除特定点或颜色）
       参数:
           boundaries: 3D空间边界
           downsample: 是否下采样
           downsample_r: 下采样半径
           excluded_pts: 需排除的点云
           exclude_threshold: 排除距离阈值
           exclude_colors: 需排除的颜色列表
       返回:
           pcd: 提取的点云 [N, 3]
       """
        assert len(view_idx_ls) == 1
        # extract point cloud of the object instance with index inst_idx
        color = self.curr_obs_torch["color"][view_idx_ls]
        depth = self.curr_obs_torch["depth"].detach().cpu().numpy()[view_idx_ls]
        mask = np.stack(
            [self.curr_obs_torch["mask_gs"][view_idx] for view_idx in view_idx_ls],
            axis=0,
        ).transpose(0, 2, 3, 1)  # [num_view, H, W, num_inst]
        K = self.curr_obs_torch["K"].detach().cpu().numpy()[view_idx_ls]
        pose = self.curr_obs_torch["pose"].detach().cpu().numpy()[view_idx_ls]
        # if len(mask.shape) == 3:
        #     mask = instance2onehot(mask.astype(np.uint8))
        sel_mask = np.zeros(mask.shape[:3]).astype(bool)
        for inst_idx in inst_idx_ls:
            sel_mask = sel_mask | mask[..., inst_idx].astype(bool)
        for view_idx in range(sel_mask.shape[0]):
            sel_mask[view_idx] = (
                cv2.erode(
                    (sel_mask[view_idx] * 255).astype(np.uint8),
                    np.ones([2, 2], np.uint8),
                    iterations=1,
                )
                / 255
            ).astype(bool)
        pad = np.tile(np.array([[[0, 0, 0, 1]]]), [pose.shape[0], 1, 1])
        pose = np.concatenate([pose, pad], axis=1)
        pcd, _ = aggr_point_cloud_from_data(
            color,
            depth,
            K,
            pose,
            downsample=downsample,
            masks=sel_mask,
            out_o3d=False,
            boundaries=boundaries,
        )
        return pcd

    def extract_pcd_in_box(
        self,
        boundaries,
        downsample=False,
        downsample_r=0.01,
        excluded_pts=None,
        exclude_threshold=0.01,
        exclude_colors=[],
    ):
        # extract point cloud of the object instance with index inst_idx
        color = self.curr_obs_torch["color"]
        depth = self.curr_obs_torch["depth"].detach().cpu().numpy()
        K = self.curr_obs_torch["K"].detach().cpu().numpy()
        pose = self.curr_obs_torch["pose"].detach().cpu().numpy()  # [num_cam, 3, 4]
        pad = np.tile(np.array([[[0, 0, 0, 1]]]), [pose.shape[0], 1, 1])
        pose = np.concatenate([pose, pad], axis=1)
        pcd, _ = aggr_point_cloud_from_data(
            color,
            depth,
            K,
            pose,
            downsample=downsample,
            downsample_r=downsample_r,
            out_o3d=False,
            boundaries=boundaries,
            excluded_pts=excluded_pts,
            exclude_threshold=exclude_threshold,
            exclude_colors=exclude_colors,
        )
        return pcd

    def get_query_obj_pcd(self):
        """提取查询目标的点云（排除背景）"""
        color = self.curr_obs_torch["color"]
        depth = self.curr_obs_torch["depth"].detach().cpu().numpy()
        mask = self.curr_obs_torch["mask"].detach().cpu().numpy()
        mask = mask[..., 1:].sum(axis=-1) > 0
        for i in range(self.num_cam):
            mask[i] = (
                cv2.erode(
                    (mask[i] * 255).astype(np.uint8),
                    np.ones([2, 2], np.uint8),
                    iterations=1,
                )
                / 255
            ).astype(bool)
        K = self.curr_obs_torch["K"].detach().cpu().numpy()
        pose = self.curr_obs_torch["pose"].detach().cpu().numpy()  # [num_cam, 3, 4]
        pad = np.tile(np.array([[[0, 0, 0, 1]]]), [pose.shape[0], 1, 1])
        pose = np.concatenate([pose, pad], axis=1)
        pcd = aggr_point_cloud_from_data(
            color, depth, K, pose, downsample=False, masks=mask
        )
        return pcd

    def extract_mesh(self, pts, res, grid_shape):
        # :param pts: (N, 3) torch tensor in world frame
        # :param res: dict contains:
        #             - 'dist': (N) torch tensor, dist to the closest point on the surface
        #             - 'dino_feats': (N, f) torch tensor, the features of the points
        #             - 'query_masks': (N, nq) torch tensor, the query masks of the points
        #             - 'valid_mask': (N) torch tensor, whether the point is valid
        # :param grid_shape: (3) tuple, the shape of the grid
        dist = res["dist"].detach().cpu().numpy()
        dist = dist.reshape(grid_shape)
        smoothed_dist = mcubes.smooth(dist)
        vertices, triangles = mcubes.marching_cubes(smoothed_dist, 0)
        vertices = vertices.astype(np.int32)
        vertices_flat = np.ravel_multi_index(vertices.T, grid_shape)
        vertices_coords = pts.detach().cpu().numpy()[vertices_flat]

        return vertices_coords, triangles

    def create_instance_mask_mesh(self, vertices, triangles, res, out_o3d=False):
        """
        Create the instance mask mesh for visualization
        :param vertices: (N, 3) numpy array, the vertices of the mesh
        :param triangles: (M, 3) numpy array, the triangles of the mesh
        :param res: dict contains:
                    - 'dist': (N) torch tensor, dist to the closest point on the surface
                    - 'dino_feats': (N, f) torch tensor, the features of the points
                    - 'mask_*': (N, nq) torch tensor, the instance masks of the points
                    - 'valid_mask': (N) torch tensor, whether the point is valid
        """
        mask_meshes = []
        for k in res.keys():
            if k.startswith("mask"):
                mask = res[k].detach().cpu().numpy()
                num_instance = mask.shape[1]
                color_palette = sns.color_palette("deep") + sns.color_palette("bright")
                color_palette = np.asarray(color_palette)
                mask = onehot2instance(mask)  # (N, nq) -> (N)
                vertices_color = np.zeros((vertices.shape[0], 3))
                for i in range(num_instance):
                    vertices_color[mask == i] = color_palette[i]
                if out_o3d:
                    o3d_mesh = o3d.geometry.TriangleMesh(
                        vertices=o3d.utility.Vector3dVector(vertices),
                        triangles=o3d.utility.Vector3iVector(triangles[..., ::-1]),
                    )
                    o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(vertices_color)
                else:
                    vertices_color = (vertices_color * 255).astype(np.uint8)
                    vertices_color = np.concatenate(
                        [
                            vertices_color,
                            np.ones((vertices_color.shape[0], 1), dtype=np.uint8) * 255,
                        ],
                        axis=1,
                    )
                    o3d_mesh = trimesh.Trimesh(
                        vertices=vertices,
                        faces=triangles[..., ::-1],
                        vertex_colors=vertices_color,
                    )
                mask_meshes.append(o3d_mesh)
        return mask_meshes

    def create_descriptor_mesh(
        self, vertices, triangles, res, params, mask_out_bg, out_o3d=False, z_lower=0.01
    ):
        pca = params["pca"]
        features = res["dino_feats"].detach().cpu().numpy()
        mask = res["mask"].detach().cpu().numpy()
        mask = onehot2instance(mask)  # (N, nq) -> (N)
        bg = mask == 0
        features_pca = pca.transform(features)

        features_rgb = np.zeros((features_pca.shape[0], 3))

        for i in range(features_pca.shape[1]):
            if not mask_out_bg:
                features_rgb[:, i] = (features_pca[:, i] - features_pca[:, i].min()) / (
                    features_pca[:, i].max() - features_pca[:, i].min()
                )
            else:
                features_rgb[:, i] = (features_pca[:, i] - features_pca[:, i].min()) / (
                    features_pca[:, i].max() - features_pca[:, i].min()
                )
        features_rgb[bg] = np.ones(3) * 0.8
        features_rgb = features_rgb[..., ::-1]

        if out_o3d:
            features_mesh = o3d.geometry.TriangleMesh(
                vertices=o3d.utility.Vector3dVector(vertices),
                triangles=o3d.utility.Vector3iVector(triangles[..., ::-1]),
            )
            features_mesh.vertex_colors = o3d.utility.Vector3dVector(features_rgb)
        else:
            features_rgb = (features_rgb * 255).astype(np.uint8)
            features_rgb = np.concatenate(
                [
                    features_rgb,
                    np.ones((features_rgb.shape[0], 1), dtype=np.uint8) * 255,
                ],
                axis=1,
            )
            features_mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=triangles[..., ::-1],
                vertex_colors=features_rgb,
            )
        return features_mesh, features_pca.max(axis=0), features_pca.min(axis=0)

    def create_color_mesh(self, vertices, triangles, res, out_o3d=False):
        colors = res["color_tensor"].detach().cpu().numpy()
        if out_o3d:
            color_mesh = o3d.geometry.TriangleMesh(
                vertices=o3d.utility.Vector3dVector(vertices),
                triangles=o3d.utility.Vector3iVector(triangles[..., ::-1]),
            )
            color_mesh.vertex_colors = o3d.utility.Vector3dVector(colors[:, :3])
        else:
            colors = (colors * 255).astype(np.uint8)
            colors = np.concatenate(
                [colors, np.ones((colors.shape[0], 1), dtype=np.uint8) * 255], axis=1
            )
            color_mesh = trimesh.Trimesh(
                vertices=vertices, faces=triangles[..., ::-1], vertex_colors=colors
            )
        return color_mesh

    def select_features_rand(
        self, boundaries, N, per_instance=False, res=None, init_idx=-1
    ):
        # randomly select N features for object {query_text} in 3D space
        res = 0.001 if res is None else res
        dist_threshold = 0.005

        grid, grid_shape = create_init_grid(boundaries, res)
        grid = grid.to(self.device, dtype=torch.float32)

        # out = self.eval(init_grid)
        with torch.no_grad():
            out = self.batch_eval(grid, return_names=["mask"])

        dist_mask = torch.abs(out["dist"]) < dist_threshold

        label = self.curr_obs_torch["consensus_mask_label"]

        last_label = label[0]

        src_feats_list = []
        img_list = []
        src_pts_list = []
        mask = out["mask"]  # (N, num_instances) where 0 is background
        mask = mask / (mask.sum(dim=1, keepdim=True) + 1e-7)  # (N, num_instances)
        for i in range(1, len(label)):
            if label[i] == last_label and not per_instance:
                continue
            instance_mask = mask[:, i] > 0.6
            masked_pts = grid[instance_mask & dist_mask & out["valid_mask"]]

            sample_pts, sample_idx, _ = fps_np(
                masked_pts.detach().cpu().numpy(), N, init_idx=init_idx
            )
            # src_feats_list.append(out['dino_feats'][sample_idx])
            src_feats_list.append(
                self.eval(torch.from_numpy(sample_pts).to(self.device, torch.float32))[
                    "dino_feats"
                ]
            )
            src_pts_list.append(sample_pts)

            num_pts = sample_pts.shape[0]
            pose = self.curr_obs_torch["pose"][0].detach().cpu().numpy()
            K = self.curr_obs_torch["K"][0].detach().cpu().numpy()
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            img = self.curr_obs_torch["color"][0]

            cmap = cm.get_cmap("viridis")
            colors = ((cmap(np.linspace(0, 1, num_pts))[:, :3]) * 255).astype(np.int32)

            sample_pts = np.concatenate(
                [sample_pts, np.ones([num_pts, 1])], axis=-1
            )  # [num_pts, 4]
            sample_pts = np.matmul(pose, sample_pts.T)[:3].T  # [num_pts, 3]

            sample_pts_2d = sample_pts[:, :2] / sample_pts[:, 2:]  # [num_pts, 2]
            sample_pts_2d[:, 0] = sample_pts_2d[:, 0] * fx + cx
            sample_pts_2d[:, 1] = sample_pts_2d[:, 1] * fy + cy

            sample_pts_2d = sample_pts_2d.astype(np.int32)
            sample_pts_2d = sample_pts_2d.reshape(num_pts, 2)
            img = draw_keypoints(img, sample_pts_2d, colors, radius=5)
            img_list.append(img)
            last_label = label[i]

        del out
        return src_feats_list, src_pts_list, img_list

    def select_features_from_pcd(
        self,
        pcd,
        N,
        per_instance=False,
        init_idx=-1,
        vis=False,
        use_seg=True,
        use_dino=True,
        color = None,
    ):
        # pcd: (N, 3) numpy array
        dist_threshold = 0.005

        pcd_tensor = torch.from_numpy(pcd).to(self.device, dtype=self.dtype)

        with torch.no_grad():
            if use_seg:
                out = self.batch_eval(pcd_tensor, return_names=["mask"])
            else:
                out = self.batch_eval(pcd_tensor, return_names=[])

        dist_mask = torch.abs(out["dist"]) < dist_threshold

        ### handle the case of not using seg first
        if not use_seg:
            src_feats_list = []
            img_list = []  # NOTE: empty for the sake of time
            src_pts_list = []
            color_list = []
            masked_pts = pcd_tensor[dist_mask & out["valid_mask"]]

            # sample_pts, sample_idx, _ = fps_np(masked_pts.detach().cpu().numpy(), N, init_idx=init_idx)

            # batch = torch.zeros((masked_pts.shape[0],), dtype=torch.long, device=self.device)
            # ratio = (N + 100) / masked_pts.shape[0]
            # index = fps(masked_pts, batch, ratio=ratio, random_start=False)
            # sample_pts = masked_pts[index[:N]].detach().cpu().numpy()
            if N > 0:
                sample_pts, index = sample_farthest_points(
                    masked_pts[None], K=N, random_start_point=False
                )
                sample_pts = sample_pts[0].detach().cpu().numpy()
                if color is not None:
                    color_tensor = torch.from_numpy(color).to(self.device).to(self.dtype)
                    color_tensor = color_tensor[dist_mask & out["valid_mask"]]
                    color_tensor = color_tensor[index,:] 
                    color = color_tensor.detach().cpu().numpy()
                    color = color.reshape(-1,3)
            else:
                sample_pts = masked_pts.detach().cpu().numpy()

            src_pts_list.append(sample_pts)
            color_list.append(color)
            if use_dino:
                src_feats_list.append(
                    self.eval(
                        torch.from_numpy(sample_pts).to(self.device, self.dtype),
                        return_names=["dino_feats"],
                    )["dino_feats"]
                )
            return src_feats_list, src_pts_list, img_list, color_list

        label = self.curr_obs_torch["consensus_mask_label"]

        back_ground_label = label[0]

        src_feats_list = []
        img_list = []
        src_pts_list = []
        mask = out["mask"]  # (N, num_instances) where 0 is background
        mask = mask / (mask.sum(dim=1, keepdim=True) + 1e-7)  # (N, num_instances)
        label_list = list()
        for i in range(1, len(label)):
            if label[i] == back_ground_label and not per_instance:
                continue
            instance_mask = mask[:, i] > 0.6
            masked_pts = pcd_tensor[instance_mask & dist_mask & out["valid_mask"]]

            if masked_pts.shape[0] <= N / 5:
                continue

            if masked_pts.shape[0] >= N:
                sample_pts, index = sample_farthest_points(
                    masked_pts[None], K=N, random_start_point=False
                )
            else:
                print(label[i], masked_pts.shape)
                sample_pts, index = sample_farthest_points(
                    masked_pts[None],
                    K=masked_pts.shape[-1] - 1,
                    random_start_point=False,
                )
            sample_pts = sample_pts[0].detach().cpu().numpy()

            # src_feats_list.append(out['dino_feats'][sample_idx])
            if use_dino:
                src_feats_list.append(
                    self.eval(torch.from_numpy(sample_pts).to(self.device, self.dtype))[
                        "dino_feats"
                    ]
                )
            src_pts_list.append(sample_pts)
            label_list.append(label[i])

            ### skip vis if not needed
            if not vis:
                continue

            num_pts = sample_pts.shape[0]
            pose = self.curr_obs_torch["pose"][0].detach().cpu().numpy()
            K = self.curr_obs_torch["K"][0].detach().cpu().numpy()
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            img = self.curr_obs_torch["color"][0]

            cmap = cm.get_cmap("viridis")
            colors = ((cmap(np.linspace(0, 1, num_pts))[:, :3]) * 255).astype(np.int32)

            sample_pts = np.concatenate(
                [sample_pts, np.ones([num_pts, 1])], axis=-1
            )  # [num_pts, 4]
            sample_pts = np.matmul(pose, sample_pts.T)[:3].T  # [num_pts, 3]

            sample_pts_2d = sample_pts[:, :2] / sample_pts[:, 2:]  # [num_pts, 2]
            sample_pts_2d[:, 0] = sample_pts_2d[:, 0] * fx + cx
            sample_pts_2d[:, 1] = sample_pts_2d[:, 1] * fy + cy

            sample_pts_2d = sample_pts_2d.astype(np.int32)
            sample_pts_2d = sample_pts_2d.reshape(num_pts, 2)
            img = draw_keypoints(img, sample_pts_2d, colors, radius=5)
            img_list.append(img)

        del out
        return src_feats_list, src_pts_list, img_list, label_list
    
    def compute_attn(
        self,
        pcd: np.ndarray,
        mask_idx: list[int],
        fixed_pts: np.ndarray,
    ) -> np.ndarray:
        """计算点云的注意力图
        参数:
            pcd (np.ndarray): 点云 - 假设点都是有效的
            mask_idx (List[int]): 我们感兴趣的掩码索引
            fixed_pts (np.ndarray): 固定点。如果点云靠近固定点，注意力图值应该高
        返回:
            np.ndarray: 注意力图
        """
        pcd_tensor = torch.from_numpy(pcd).to(self.device, dtype=self.dtype)
        attention_map = np.zeros((pcd.shape[0],))

        with torch.no_grad():
            out = self.batch_eval(pcd_tensor, return_names=["mask"])

        # interesting masked
        mask = out["mask"]  # (N, num_instances) where 0 is background
        mask = mask / (mask.sum(dim=1, keepdim=True) + 1e-7)  # (N, num_instances)
        for i in mask_idx:
            instance_mask = mask[:, i] > 0.6
            attention_map[instance_mask.cpu().numpy()] = 1.0

        # fixed pts
        if len(fixed_pts) > 0:
            dist = np.linalg.norm(pcd[None] - fixed_pts[:, None, :3], axis=2).min(
                axis=0
            )
            attention_map[dist < 0.005] = 1.0

        return attention_map

    def select_features_rand_v2(self, boundaries, N, per_instance=False):
        N_per_cam = N // self.num_cam
        src_feats_list = []
        img_list = []
        src_pts_list = []
        label = self.curr_obs_torch["mask_label"][0]
        last_label = label[0]
        for i in range(1, len(label)):
            if label[i] == last_label and not per_instance:
                continue
            src_pts_np = []
            for cam_i in range(self.num_cam):
                instance_mask = (
                    (self.curr_obs_torch["mask"][cam_i, :, :, i])
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(bool)
                )
                depth_i = self.curr_obs_torch["depth"][cam_i].detach().cpu().numpy()
                K_i = self.curr_obs_torch["K"][cam_i].detach().cpu().numpy()
                pose_i = self.curr_obs_torch["pose"][cam_i].detach().cpu().numpy()
                pose_i = np.concatenate([pose_i, np.array([[0, 0, 0, 1]])], axis=0)
                valid_depth = (depth_i > 0.0) & (depth_i < 1.5)
                instance_mask = instance_mask & valid_depth
                instance_mask = (instance_mask * 255).astype(np.uint8)
                # plt.subplot(1, 2, 1)
                # plt.imshow(instance_mask)
                instance_mask = cv2.erode(
                    instance_mask, np.ones([15, 15], np.uint8), iterations=1
                )
                # plt.subplot(1, 2, 2)
                # plt.imshow(instance_mask)
                # plt.show()
                instance_mask_idx = np.array(instance_mask.nonzero()).T  # (num_pts, 2)
                sel_idx, _, _ = fps_np(instance_mask_idx, N_per_cam)

                sel_depth = depth_i[sel_idx[:, 0], sel_idx[:, 1]]

                src_pts = np.zeros([N_per_cam, 3])
                src_pts[:, 0] = (sel_idx[:, 1] - K_i[0, 2]) * sel_depth / K_i[0, 0]
                src_pts[:, 1] = (sel_idx[:, 0] - K_i[1, 2]) * sel_depth / K_i[1, 1]
                src_pts[:, 2] = sel_depth

                # sample_pts = np.concatenate([sample_pts, np.ones([N, 1])], axis=-1) # [num_pts, 4]
                # sample_pts = np.matmul(pose, sample_pts.T)[:3].T # [num_pts, 3] # world to camera

                src_pts = np.matmul(
                    np.linalg.inv(pose_i),
                    np.concatenate([src_pts, np.ones([N_per_cam, 1])], axis=-1).T,
                )[:3].T  # [num_pts, 3] # camera to world

                src_pts_np.append(src_pts)
            sample_pts = np.concatenate(src_pts_np, axis=0)
            src_pts_list.append(sample_pts)
            src_feats_list.append(
                self.eval(torch.from_numpy(sample_pts).to(self.device, torch.float32))[
                    "dino_feats"
                ]
            )

            cmap = cm.get_cmap("jet")
            colors = ((cmap(np.linspace(0, 1, N))[:, :3]) * 255).astype(np.int32)

            pose = self.curr_obs_torch["pose"][0].detach().cpu().numpy()
            K = self.curr_obs_torch["K"][0].detach().cpu().numpy()
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            img = self.curr_obs_torch["color"][0]

            sample_pts = np.concatenate(
                [sample_pts, np.ones([N, 1])], axis=-1
            )  # [num_pts, 4]
            sample_pts = np.matmul(pose, sample_pts.T)[:3].T  # [num_pts, 3]

            sample_pts_2d = sample_pts[:, :2] / sample_pts[:, 2:]  # [num_pts, 2]
            sample_pts_2d[:, 0] = sample_pts_2d[:, 0] * fx + cx
            sample_pts_2d[:, 1] = sample_pts_2d[:, 1] * fy + cy

            sample_pts_2d = sample_pts_2d.astype(np.int32)
            sample_pts_2d = sample_pts_2d.reshape(N, 2)
            img = draw_keypoints(img, sample_pts_2d, colors, radius=5)
            img_list.append(img)
            last_label = label[i]

        return src_feats_list, src_pts_list, img_list

    def rigid_tracking(
        self, src_feat_info, last_match_pts_list, boundaries, rand_ptcl_num
    ):
        lr = 0.01
        iter_num = 100
        reg_w = 1.0
        dist_w = 100.0
        oob_w = 0.0

        src_feats = [src_feat_info[k]["src_feats"] for k in src_feat_info.keys()]
        src_feats = torch.cat(
            src_feats, dim=0
        )  # [num_instance * rand_ptcl_num, feat_dim]

        num_instance = len(last_match_pts_list)
        last_match_pts_np = np.stack(
            last_match_pts_list, axis=0
        )  # [num_instance, rand_ptcl_num, 3]
        assert last_match_pts_np.shape[:2] == (num_instance, rand_ptcl_num)

        last_match_pts_tensor = torch.from_numpy(last_match_pts_np).to(
            self.device, dtype=torch.float32
        )
        from pytorch3d.transforms import Transform3d
        from pytorch3d.transforms.so3 import so3_exp_map

        # T = torch.zeros((num_instance, 3, 4)).to(self.device, dtype=torch.float32)
        # T.requires_grad_()
        # T = SE3.Identity(1).to(self.device, dtype=torch.float32)
        t_params = torch.zeros(num_instance, 3, requires_grad=True)
        # r_params = torch.randn(num_instance, 3, 3, requires_grad=True)
        # r_params = torch.eye(3).repeat(num_instance, 1, 1).to(self.device, dtype=torch.float32).requires_grad_()
        log_r_params = torch.zeros(num_instance, 3, requires_grad=True)
        optimizer = torch.optim.Adam(
            [t_params, log_r_params], lr=lr, betas=(0.9, 0.999)
        )

        loss_list = []
        feat_loss_list = []
        dist_loss_list = []
        reg_loss_list = []
        oob_loss_list = []
        for iter_idx in range(iter_num):
            # last_match_pts_tensor_homo = torch.cat([last_match_pts_tensor, torch.ones((num_instance, rand_ptcl_num, 1)).to(self.device, dtype=torch.float32)], dim=-1).permute(0, 2, 1) # [num_instance, 4, rand_ptcl_num]
            # curr_match_pts = torch.bmm(T, last_match_pts_tensor_homo).permute(0, 2, 1) # [num_instance, rand_ptcl_num, 3]
            # curr_match_pts = curr_match_pts.reshape(-1, 3)
            r_params = so3_exp_map(log_r_params)
            T = (
                Transform3d(device=self.device, dtype=torch.float32)
                .rotate(r_params)
                .translate(t_params)
            )
            curr_match_pts = T.transform_points(last_match_pts_tensor).reshape(-1, 3)
            out = self.eval(curr_match_pts, return_names=["dino_feats"])
            curr_feats = out["dino_feats"]  # [num_instance * rand_ptcl_num, feat_dim]
            curr_dist = (
                out["dist"] * out["valid_mask"]
            )  # [num_instance * rand_ptcl_num]
            feat_loss = (
                torch.norm((curr_feats - src_feats), dim=-1) * out["valid_mask"]
            ).mean()
            dist_loss = dist_w * torch.clamp(curr_dist, min=0).mean()
            reg_loss = reg_w * (torch.norm(t_params) + torch.norm(log_r_params))
            oob_loss = (
                oob_w
                * (
                    torch.clamp(curr_match_pts[:, 0] - boundaries["x_upper"], min=0)
                    + torch.clamp(boundaries["x_lower"] - curr_match_pts[:, 0], min=0)
                    + torch.clamp(curr_match_pts[:, 1] - boundaries["y_upper"], min=0)
                    + torch.clamp(boundaries["y_lower"] - curr_match_pts[:, 1], min=0)
                    + torch.clamp(curr_match_pts[:, 2] - boundaries["z_upper"], min=0)
                    + torch.clamp(boundaries["z_lower"] - curr_match_pts[:, 2], min=0)
                ).mean()
            )
            loss = feat_loss + dist_loss + reg_loss  # + oob_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # record loss for debug
            loss_list.append(loss.item())
            feat_loss_list.append(feat_loss.item())
            dist_loss_list.append(dist_loss.item())
            reg_loss_list.append(reg_loss.item())
            oob_loss_list.append(oob_loss.item())

        # plt.plot(loss_list, label='loss')
        # plt.plot(feat_loss_list, label='feat_loss')
        # plt.plot(dist_loss_list, label='dist_loss')
        # plt.plot(reg_loss_list, label='reg_loss')
        # plt.legend()
        # plt.show()

        match_pts_list = []
        for i in range(num_instance):
            match_pts_list.append(
                curr_match_pts[i * rand_ptcl_num : (i + 1) * rand_ptcl_num]
                .detach()
                .cpu()
                .numpy()
            )

        return {
            "match_pts_list": match_pts_list,
        }

    def vis_curr_mask(self):
        # return vis_mask, which is a numpy array of shape [num_cam, H, W, 3]. It can be visualized using cv2
        vis_mask = np.zeros((self.num_cam, self.H, self.W, 3))
        for i in range(self.num_cam):
            color = (self.curr_obs_torch["color"][i] * 255).astype(np.uint8)
            mask = (
                self.curr_obs_torch["mask"][i].detach().cpu().numpy()
            )  # [H, W, num_instance]
            mask = onehot2instance(mask)  # [H, W]
            jet_cmap = cm.get_cmap("jet")
            mask_colors = (jet_cmap(mask / mask.max())[..., :3] * 255).astype(np.uint8)
            vis_mask[i] = (0.5 * color + 0.5 * mask_colors).astype(np.uint8)
        return vis_mask.astype(np.uint8)

    def clear_xmem_memory(self):
        for xmem_proc in self.xmem_processors:
            xmem_proc.clear_memory()
        self.xmem_first_mask_loaded = False
        self.env_pcd =None

    def close(self):
        del self.curr_obs_torch
        del self.ground_dino_model
        del self.sam_model
        del self.dinov2_feat_extractor
        if self.feat_backbone != "dinov2":
            del self.feat_extractor
        for xmem_proc in self.xmem_processors:
            del xmem_proc


def random_named_css_colors(num_colors: int):
    """
    Returns a list of randomly selected named CSS colors.

    Args:
    - num_colors (int): Number of random colors to generate.

    Returns:
    - list: List of randomly selected named CSS colors.
    """
    # List of named CSS colors
    named_css_colors = [
        "aliceblue",
        "antiquewhite",
        "aqua",
        "aquamarine",
        "azure",
        "beige",
        "bisque",
        "black",
        "blanchedalmond",
        "blue",
        "blueviolet",
        "brown",
        "burlywood",
        "cadetblue",
        "chartreuse",
        "chocolate",
        "coral",
        "cornflowerblue",
        "cornsilk",
        "crimson",
        "cyan",
        "darkblue",
        "darkcyan",
        "darkgoldenrod",
        "darkgray",
        "darkgreen",
        "darkgrey",
        "darkkhaki",
        "darkmagenta",
        "darkolivegreen",
        "darkorange",
        "darkorchid",
        "darkred",
        "darksalmon",
        "darkseagreen",
        "darkslateblue",
        "darkslategray",
        "darkslategrey",
        "darkturquoise",
        "darkviolet",
        "deeppink",
        "deepskyblue",
        "dimgray",
        "dimgrey",
        "dodgerblue",
        "firebrick",
        "floralwhite",
        "forestgreen",
        "fuchsia",
        "gainsboro",
        "ghostwhite",
        "gold",
        "goldenrod",
        "gray",
        "green",
        "greenyellow",
        "grey",
        "honeydew",
        "hotpink",
        "indianred",
        "indigo",
        "ivory",
        "khaki",
        "lavender",
        "lavenderblush",
        "lawngreen",
        "lemonchiffon",
        "lightblue",
        "lightcoral",
        "lightcyan",
        "lightgoldenrodyellow",
        "lightgray",
        "lightgreen",
        "lightgrey",
        "lightpink",
        "lightsalmon",
        "lightseagreen",
        "lightskyblue",
        "lightslategray",
        "lightslategrey",
        "lightsteelblue",
        "lightyellow",
        "lime",
        "limegreen",
        "linen",
        "magenta",
        "maroon",
        "mediumaquamarine",
        "mediumblue",
        "mediumorchid",
        "mediumpurple",
        "mediumseagreen",
        "mediumslateblue",
        "mediumspringgreen",
        "mediumturquoise",
        "mediumvioletred",
        "midnightblue",
        "mintcream",
        "mistyrose",
        "moccasin",
        "navajowhite",
        "navy",
        "oldlace",
        "olive",
        "olivedrab",
        "orange",
        "orangered",
        "orchid",
        "palegoldenrod",
        "palegreen",
        "paleturquoise",
        "palevioletred",
        "papayawhip",
        "peachpuff",
        "peru",
        "pink",
        "plum",
        "powderblue",
        "purple",
        "rebeccapurple",
        "red",
        "rosybrown",
        "royalblue",
        "saddlebrown",
        "salmon",
        "sandybrown",
        "seagreen",
        "seashell",
        "sienna",
        "silver",
        "skyblue",
        "slateblue",
        "slategray",
        "slategrey",
        "snow",
        "springgreen",
        "steelblue",
        "tan",
        "teal",
        "thistle",
        "tomato",
        "turquoise",
        "violet",
        "wheat",
        "white",
        "whitesmoke",
        "yellow",
        "yellowgreen",
    ]

    # Sample random named CSS colors
    return random.sample(named_css_colors, min(num_colors, len(named_css_colors)))


def get_class_color_dict():
    class_color_dict = {
        "soda can": "green",
        "pad": "purple",
        "Coca-cola red can": "red",
        "Pepsi blue can": "blue",
        "red pad": "orange",
        "blue pad": "purple",
    }
    return class_color_dict


def mask_to_polygon(mask: np.ndarray):
    # Find contours in the binary mask
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Find the contour with the largest area
    largest_contour = max(contours, key=cv2.contourArea)

    # Extract the vertices of the contour
    polygon = largest_contour.reshape(-1, 2).tolist()

    return polygon


def compare_dino_dinov2_time():
    model_type = "dinov2"
    device = "cuda"
    fusion = Fusion(
        num_cam=4, feat_backbone=model_type, device=device, dtype=torch.float16
    )
    for i in range(11):
        if i == 1:
            start_time = time.time()
        img = (np.random.randn(4, 240, 320, 3) * 255).astype(np.uint8)
        params = {
            "patch_h": img.shape[1] // 10,
            "patch_w": img.shape[2] // 10,
        }
        fusion.extract_features(img, params)
    print(f"{model_type} time: {time.time() - start_time}")


def compare_float_prec():
    model_type = "dinov2"
    device = "cuda"
    fusion = Fusion(
        num_cam=4, feat_backbone=model_type, device=device, dtype=torch.float16
    )
    img = (np.random.randn(4, 240, 320, 3) * 255).astype(np.uint8)
    params = {
        "patch_h": img.shape[1] // 10,
        "patch_w": img.shape[2] // 10,
    }
    feats = fusion.extract_features(img, params)

    fusion_full = Fusion(
        num_cam=4, feat_backbone=model_type, device=device, dtype=torch.float32
    )
    feats_full = fusion_full.extract_features(img, params)

    print("feat diff: ", torch.norm(feats - feats_full, dim=-1).mean())
    print("feat diff max: ", torch.max(torch.abs(feats - feats_full)))


def test_grounded_sam():
    img = cv2.imread("/home/yixuan/bdai/general_dp/left_bottom_view_color_0.png")
    queries = ["mug", "rack", "table"]
    thresholds = [0.3]
    device = "cuda"
    curr_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_file = os.path.join(
        curr_path, "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    )
    grounded_checkpoint = os.path.join(curr_path, "ckpts/groundingdino_swint_ogc.pth")
    sam_checkpoint = os.path.join(curr_path, "ckpts/sam_vit_h_4b8939.pth")
    if not os.path.exists(grounded_checkpoint):
        print("Downloading GroundedSAM model...")
        ckpts_dir = os.path.join(curr_path, "ckpts")
        os.system(f"mkdir -p {ckpts_dir}")
        # os.system('wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth')
        # os.system(f'mv groundingdino_swinb_cogcoor.pth {ckpts_dir}')
        os.system(
            "wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
        )
        os.system(f"mv groundingdino_swint_ogc.pth {ckpts_dir}")
    # if not os.path.exists(sam_checkpoint):
    #     print("Downloading SAM model...")
    #     ckpts_dir = os.path.join(curr_path, "ckpts")
    #     os.system(f"mkdir -p {ckpts_dir}")
    #     os.system(
    #         "wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
    #     )
    #     os.system(f"mv sam_vit_h_4b8939.pth {ckpts_dir}")
    if not os.path.exists(sam_checkpoint):
        raise FileNotFoundError(
            f"MobileSAM checkpoint not found: {sam_checkpoint}. "
            "请将 mobile_sam.pt 放到 ckpts/ 下，或修改此路径。"
        )
    ground_dino_model = GroundingDINOModel(
        config_file, grounded_checkpoint, device=device
    )
    # 按 MobileSAM 官方指引加载
    model_type = "vit_t"
    mobile_sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    mobile_sam.to(device=device)
    mobile_sam.eval()
    sam_model = SamPredictor(mobile_sam)
    mask, label, mask_conf, _ = grounded_instance_sam_new_ver(
        img, queries, ground_dino_model, sam_model, thresholds
    )
    plt.imshow(mask[0])
    plt.show()


if __name__ == "__main__":
    # compare_dino_dinov2_time()
    # compare_float_prec()
    test_grounded_sam()
