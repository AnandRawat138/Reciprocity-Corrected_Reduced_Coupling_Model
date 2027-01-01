"""openEMS smoke test: import, version, API surface."""
import os,sys
OE=os.environ.get("OPENEMS_INSTALL_PATH",str(__import__("pathlib").Path.home()/"Downloads/openEMS_x64_v0.37.0-rc1_msvc/openEMS"))
os.environ["OPENEMS_INSTALL_PATH"]=OE; os.environ["CSXCAD_INSTALL_PATH"]=OE; os.add_dll_directory(OE)
import openEMS,CSXCAD
print("openEMS",openEMS.__version__,"CSXCAD",CSXCAD.__version__)
print([a for a in dir(openEMS.openEMS) if not a.startswith("_")])
