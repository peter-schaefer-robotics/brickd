"""`lerobot-train` with weighted frame sampling (SO101_FRAME_WEIGHTS=<npy> from src/training/frame_weights.py).

LeRobot 0.7.0 samples map-style datasets with EpisodeAwareSampler (a seeded permutation per epoch). This wrapper
replaces the per-epoch permutation by `torch.multinomial(weights, n, replacement=True)` over the same frame
positions, seeded from (seed, epoch) as before, so resume stays deterministic. Everything else is unchanged.
Without the env var it is plain lerobot-train.

    SO101_FRAME_WEIGHTS=data_frame_weights.npy python -m src.training.weighted_train <lerobot-train args>
"""
import os
import numpy as np
import torch


def patch(weights_path: str):
    from lerobot.datasets import sampler as S
    full = torch.as_tensor(np.load(weights_path), dtype=torch.double)
    cls = S.EpisodeAwareSampler

    def position_weights(self):
        if getattr(self, '_pos_w', None) is None:
            lengths = np.diff(np.r_[0, self._cum_lengths]); idx = np.concatenate([np.arange(s, s + n) for s, n in zip(self._starts, lengths)])
            if idx.max() >= len(full): raise ValueError(f'frame weights cover {len(full)} frames, dataset index {idx.max()}')
            self._pos_w = full[torch.as_tensor(idx)].clamp_min(1e-6)
        return self._pos_w

    def _iter_epoch(self, epoch, start):
        if not self.shuffle:
            for k in range(start, self._num_frames): yield self._frame_index(k)
            return
        order = torch.multinomial(position_weights(self), self._num_frames, replacement=True, generator=self._epoch_generator(epoch))
        for k in range(start, self._num_frames): yield self._frame_index(int(order[k]))

    cls._iter_epoch = _iter_epoch
    print(f'[weighted_train] frame weights {weights_path}: {len(full)} frames, mean {full.mean():.3f}, max {full.max():.2f}', flush=True)


def main():
    w = os.environ.get('SO101_FRAME_WEIGHTS')
    if w: patch(w)
    from lerobot.scripts import lerobot_train

    if os.environ.get('SO101_FP32_TRAINABLE') == '1':
        make_optimizer = lerobot_train.make_optimizer_and_scheduler

        def make_fp32_optimizer(cfg, policy):
            trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
            with torch.no_grad():
                for parameter in trainable:
                    if parameter.is_floating_point() and parameter.dtype != torch.float32:
                        parameter.data = parameter.data.float()
            print(f'[weighted_train] FP32 trainable tensors: {len(trainable)}', flush=True)
            return make_optimizer(cfg, policy)

        lerobot_train.make_optimizer_and_scheduler = make_fp32_optimizer
    lerobot_train.main()


if __name__ == '__main__': main()
