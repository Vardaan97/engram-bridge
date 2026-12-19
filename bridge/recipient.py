"""Architecture contract only. A new family also needs a checkpoint/forward backend."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Recipient:
    family: str
    width: int
    streams: int = 4
    default_site: int | None = None

    @property
    def residual_width(self):
        return self.width*self.streams

    def cache_bytes(self, tokens):
        return tokens*self.residual_width*2

    def check(self, cfg, site):
        if cfg.hidden_size!=self.width or cfg.hc_count!=self.streams:
            raise ValueError(f'residual shape does not match {self.family}')
        if not 0<site<cfg.num_hidden_layers:
            raise ValueError('invalid recipient site')
        if any(p>site for p in cfg.ple_layer_ids):
            raise ValueError('site must follow all native PLE blocks')


QWEN4=Recipient('Qwen4-35B-A3B',2048,default_site=31)
FLASH_NEXT=Recipient('Qwen3.8-Flash-Next',2560)
