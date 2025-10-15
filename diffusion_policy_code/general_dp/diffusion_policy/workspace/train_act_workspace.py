if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import time
import hydra
import torch
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
import shutil
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.act_policy import ACTPolicy # ACT策略类
from diffusion_policy.dataset.base_dataset import BaseImageDataset # 基础图像数据集类
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner # 基础环境运行器类
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.common.time_utils import get_time_now
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler

# 注册OmegaConf解析器，用于在配置文件中使用eval函数
OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainACTWorkspace(BaseWorkspace):
    """
    ACT模型训练工作区类，继承自基础工作区类
    负责管理ACT模型的训练过程，包括数据加载、模型训练、验证、评估等
    """
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        """
       初始化训练工作区
       :param cfg: 配置参数（OmegaConf对象）
       :param output_dir: 输出目录，用于保存日志、checkpoint等
       """
        super().__init__(cfg, output_dir=output_dir)

        if hasattr(cfg, 'is_real'):
            self.is_real = cfg.is_real
        else:
            self.is_real = False

        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # 配置模型（根据配置文件实例化ACT策略模型）
        self.model: ACTPolicy = hydra.utils.instantiate(cfg.policy)

        # 初始化EMA模型（指数移动平均模型，用于提高模型稳定性）
        # 注释：原代码中EMA模型部分被注释掉，可能处于调试阶段
        # self.ema_model: ACTPolicy = None
        # if cfg.training.use_ema:
        #     self.ema_model = copy.deepcopy(self.model)

        # configure training state
        # self.optimizer = hydra.utils.instantiate(
        #     cfg.optimizer, params=self.model.parameters())
        self.optimizer=self.model.configure_optimizers()

        # configure training state
        self.global_step = 0   # 全局训练步数
        self.epoch = 0         # 当前训练轮次

    def run(self):
        """
        运行训练主循环
        """
        start_time = get_time_now()
        cfg = copy.deepcopy(self.cfg)

        # 恢复训练（如果配置中设置了resume）
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f"从checkpoint恢复训练 {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        # 配置数据集（根据配置文件实例化数据集）
        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # 配置EMA（指数移动平均）
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)

        # 配置环境（如果不是真实环境）
        if not self.is_real:
            env_runner: BaseImageRunner
            # 检查是否需要进行环境rollout（策略在环境中执行）
            is_env_rollout = ((cfg.task.env_runner.n_test + cfg.task.env_runner.n_train + cfg.task.env_runner.n_test_vis + cfg.task.env_runner.n_train_vis) > 0)
            if is_env_rollout:
                env_runner = hydra.utils.instantiate(
                    cfg.task.env_runner,
                    output_dir=self.output_dir)
                assert isinstance(env_runner, BaseImageRunner)
        else:
            is_env_rollout = False # 真实环境下不进行模拟rollout

        # configure logging
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update(
            {
                "output_dir": self.output_dir,
            }
        )

        # configure checkpoint
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        # device transfer
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if cfg.training.use_ema:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        # save batch for sampling
        train_sampling_batch = None

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1

        # 训练主循环
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        with JsonLogger(log_path) as json_logger:
            for local_epoch_idx in range(cfg.training.num_epochs):
                step_log = dict()
                # ========= 本轮训练 ==========
                train_losses = list()
                # 使用tqdm创建进度条
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                        leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        # iter_start = time.time()
                        # device transfer
                        # device_start = time.time()
                        
                        # remove d3fields entry with empty points
                        # if 'd3fields' in batch['obs']:
                        #     d3fields = batch['obs']['d3fields']
                        #     d3fields_mask = torch.any(d3fields[:, :, :3, :] == 0, dim=-1) # (B, T, 3)
                        #     d3fields_mask = torch.any(d3fields_mask, dim=-1) # (B, T)
                        #     d3fields_mask = torch.any(d3fields_mask, dim=-1) # (B,)
                        #     if (~d3fields_mask).max() == False:
                        #         continue
                        #     for key in batch['obs']:
                        #         batch['obs'][key] = batch['obs'][key][~d3fields_mask]
                        #     batch['action'] = batch['action'][~d3fields_mask]

                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            train_sampling_batch = batch
                        # print(f'device transfer time: {time.time()-device_start}')

                        # compute loss
                        # forward_start = time.time()
                        # 计算损失
                        raw_loss = self.model.compute_loss(batch)
                        # print(f'forward time: {time.time()-forward_start}')
                        # backward_start = time.time()
                        # 梯度累积：将损失除以累积步数
                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        # 反向传播计算梯度
                        loss.backward()

                        # step optimizer
                        if self.global_step % cfg.training.gradient_accumulate_every == 0:
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                        # print(f'backward time: {time.time()-backward_start}')
                        
                        # 更新EMA模型（如果启用
                        ema_start = time.time()
                        if cfg.training.use_ema:
                            ema.step(self.model)
                        # print(f'ema time: {time.time()-ema_start}')

                        # logging
                        # logging_start = time.time()
                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        step_log = {
                            'train_loss': raw_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': self.optimizer.param_groups[0]['lr'],
                            'time_hrs': (get_time_now() - start_time).total_seconds() / (60*60),
                        }

                        is_last_batch = (batch_idx == (len(train_dataloader)-1))
                        if not is_last_batch:
                            # log of last step is combined with validation and rollout
                            wandb_run.log(step_log, step=self.global_step)
                            json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None) \
                            and batch_idx >= (cfg.training.max_train_steps-1):
                            break
                        # print(f'logging time: {time.time()-logging_start}')
                        # print(f'iter time: {time.time()-iter_start}')
                        # print()

                # 本轮训练结束，计算平均训练损失
                # 用平均损失替换单步损失
                train_loss = np.mean(train_losses)
                step_log['train_loss'] = train_loss

                # ========= 本轮验证 ==========
                # 选择要评估的模型（EMA模型或原始模型）
                policy = self.model
                if cfg.training.use_ema:
                    policy = self.ema_model
                policy.eval() # 设置模型为评估模式
                
                # checkpoint
                if (self.epoch % cfg.training.checkpoint_every) == 0:
                    # checkpointing
                    if cfg.checkpoint.save_last_ckpt:
                        time.sleep(1) # wait for the checkpoint to be written
                        self.save_checkpoint(use_thread=False)
                        time.sleep(1) # wait for the checkpoint to be written
                    if cfg.checkpoint.save_last_snapshot:
                        time.sleep(1) # wait for the checkpoint to be written
                        self.save_snapshot(use_thread=False)
                        time.sleep(1) # wait for the checkpoint to be written

                # 在环境中执行策略（Rollout）
                if is_env_rollout:
                    if (self.epoch % cfg.training.rollout_every) == 0 and self.epoch > 0:
                        # try:
                        runner_log = env_runner.run(policy)
                        # log all
                        step_log.update(runner_log)
                        # except Exception as e:
                        #     print(f"Error running rollout: {e}")
                        #     print("Skipping rollout")

                # run validation
                if (self.epoch % cfg.training.val_every) == 0:
                    with torch.no_grad(): # 关闭梯度计算，节省内存并加速
                        val_losses = list()
                        val_action_mse_errors = list() # 动作预测的MSE误差
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                print('get data')
                                # if 'd3fields' in batch['obs']:
                                #     d3fields = batch['obs']['d3fields']
                                #     d3fields_mask = torch.any(d3fields[:, :, :3, :] == 0, dim=-1) # (B, T, 3)
                                #     d3fields_mask = torch.any(d3fields_mask, dim=-1) # (B, T)
                                #     d3fields_mask = torch.any(d3fields_mask, dim=-1) # (B,)
                                #     if (~d3fields_mask).max() == False:
                                #         continue
                                #     for key in batch['obs']:
                                #         batch['obs'][key] = batch['obs'][key][~d3fields_mask]
                                #     batch['action'] = batch['action'][~d3fields_mask]
                                print('batch fliter')
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                print('batch to device done')
                                loss = self.model.compute_loss(batch)
                                print('loss compute done')
                                val_losses.append(loss)
                                print('append done')
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                                print('break done')

                                # 预测动作并计算MSE误差
                                result = policy.predict_action(batch['obs'])
                                pred_action = result['action_pred']
                                mse = torch.nn.functional.mse_loss(pred_action, batch['action'])
                                val_action_mse_errors.append(mse.item())
                                
                        if len(val_losses) > 0:
                            val_loss = torch.mean(torch.tensor(val_losses)).item()
                            # log epoch average validation loss
                            step_log['val_loss'] = val_loss
                            step_log['val_action_mse_error'] = np.mean(val_action_mse_errors)
                    print('finish validation')

                # 在训练数据上进行扩散采样（评估模型在训练数据上的表现）
                if (self.epoch % cfg.training.sample_every) == 0:
                    with torch.no_grad():
                        # sample trajectory from training set, and evaluate difference
                        batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                        obs_dict = batch['obs']
                        gt_action = batch['action']
                        is_pad = batch['is_pad']
                        
                        result = policy.predict_action(obs_dict)
                        pred_action = result['action_pred']
                        all_mse = torch.nn.functional.mse_loss(pred_action, gt_action, reduction='none')
                        mse = (all_mse * ~is_pad.unsqueeze(-1)).mean()
                        step_log['train_action_mse_error'] = mse.item()
                        del batch
                        del obs_dict
                        del gt_action
                        del result
                        del pred_action
                        del mse
                    print('sampling done')

                
                # checkpoint
                if (self.epoch % cfg.training.checkpoint_every) == 0: # and self.epoch > 0:
                    # sanitize metric names
                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value
                    
                    # strategy 1: save topk checkpoints
                    # # We can't copy the last checkpoint here
                    # # since save_checkpoint uses threads.
                    # # therefore at this point the file might have been empty!
                    # topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)

                    # if topk_ckpt_path is not None:
                    #     time.sleep(1) # wait for the checkpoint to be written
                    #     self.save_checkpoint(path=topk_ckpt_path)
                    #     time.sleep(1) # wait for the checkpoint to be written
                    
                    # strategy 2: save checkpoint at this epoch
                    time.sleep(1)
                    self.save_checkpoint(tag=f'epoch={self.epoch:03d}', use_thread=False)
                    time.sleep(1)
                    
                    print('checkpoint done')
                # ========= 本轮验证结束 ==========
                policy.train() # 将模型切换回训练模式

                # end of epoch
                # log of last step is combined with validation and rollout
                wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1
                # print('epoch done')

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    """主函数：实例化训练工作区并运行训练"""
    workspace = TrainACTWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
