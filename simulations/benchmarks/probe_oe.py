import sys; sys.path.insert(0,"."); import numpy as np
from src.simulation.openems2d import *
chi=np.zeros((16,16),complex); y=np.arange(16)-7.5; chi[np.hypot(y[:,None],y[None])<7]=2
r=run(chi,.2,0.,"simulations/openems/_t",keep=True)
print({k:(v.shape if hasattr(v,"shape") else v) for k,v in r.items() if k!="mesh"},[m.shape for m in r["mesh"]],r["mesh"][2])
