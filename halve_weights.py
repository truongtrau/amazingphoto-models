# SFace with 16-bit weights, widened to 32 bit when loaded; same calculation. Weights are no longer inputs.
import onnx,sys,numpy as np
from onnx import helper as h,numpy_helper as n,TensorProto as T
m=onnx.load(sys.argv[1]);g=m.graph;names={i.name for i in g.initializer}
keep=[i for i in g.input if i.name not in names];del g.input[:];g.input.extend(keep)
new=[];casts=[]
for t in g.initializer:
    a=n.to_array(t)
    if a.dtype==np.float32 and a.size>64:
        assert np.abs(a).max()<65000;new.append(n.from_array(a.astype(np.float16),t.name+'_16'));casts.append(h.make_node('Cast',[t.name+'_16'],[t.name],to=T.FLOAT))
    else:new.append(t)
del g.initializer[:];g.initializer.extend(new);nodes=casts+list(g.node);del g.node[:];g.node.extend(nodes)
print('ir',m.ir_version,[(o.domain,o.version) for o in m.opset_import],sorted({x.op_type for x in g.node}))
if m.ir_version<4:m.ir_version=4
onnx.checker.check_model(m);onnx.save(m,sys.argv[2])
