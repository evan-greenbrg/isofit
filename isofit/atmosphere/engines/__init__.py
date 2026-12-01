from .kernel_flows import KernelFlowsRT
from .libradtran import LibRadTranRT
from .modtran import ModtranRT
from .rtsos import RtsosRT
from .six_s import SixSRT
from .sRTMnet import SimulatedModtranRT

Engines = {
    "kernelflows": KernelFlowsRT,
    "modtran": ModtranRT,
    "sixs": SixSRT,
    "srtmnet": SimulatedModtranRT,
    "libradtran": LibRadTranRT,
    "rtsos": RtsosRT,
    "prebuilt": None,
}
