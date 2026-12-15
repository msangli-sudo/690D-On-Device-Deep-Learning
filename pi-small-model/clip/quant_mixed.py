"""Mixed-precision int8 for MobileCLIP2-S0 image: quantise only the heavy convolutions, keep sensitive layers
(depthwise convs, layer-scale paths, attention) in float. Same 50-frame test as quant_sweep.py."""
import json, sys, time
from pathlib import Path
import numpy as np, onnx
from onnxruntime.quantization import quantize_static, QuantType, QuantFormat, CalibrationMethod
sys.path.insert(0, str(Path(__file__).parent))
import quant_sweep as qs  # reuses its data, text table, fp32 reference (re-runs its sweep only if run as main)

m = onnx.load(str(qs.M / "image_pre.onnx"))
init = {i.name: i for i in m.graph.initializer}
convs = [n for n in m.graph.node if n.op_type == "Conv"]


def group(n):
    return next((a.i for a in n.attribute if a.name == "group"), 1)


def kernel(n):
    w = init.get(n.input[1])
    return tuple(w.dims[2:]) if w is not None else None


depthwise = [n.name for n in convs if group(n) > 1]
pointwise = [n.name for n in convs if group(n) == 1 and kernel(n) == (1, 1)]
other = [n.name for n in m.graph.node if n.op_type != "Conv"]
print(f"convs {len(convs)}: depthwise {len(depthwise)}, 1x1 {len(pointwise)}, other {len(convs)-len(depthwise)-len(pointwise)}")

configs = {
    "1x1 convs only, MinMax": dict(nodes_to_quantize=pointwise),
    "1x1 convs only, Percentile 99.999": dict(nodes_to_quantize=pointwise, calibrate_method=CalibrationMethod.Percentile,
                                              extra_options={"CalibPercentile": 99.999}),
    "all convs except depthwise, MinMax": dict(op_types_to_quantize=["Conv"], nodes_to_exclude=depthwise),
    "1x1 convs except stage 0, MinMax": dict(nodes_to_quantize=[n for n in pointwise if "stages.0" not in n and "stem" not in n]),
}
rows = []
for i, (name, kw) in enumerate(configs.items()):
    f = qs.M / f"image_mixed_{i}.onnx"
    t = time.time()
    quantize_static(str(qs.M / "image_pre.onnx"), str(f), qs.Calib(100), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, **kw)
    out = qs.run(f)
    cos = float((out * qs.ref).sum(1).mean())
    same = float(((out @ qs.E.T).argmax(1) == (qs.ref @ qs.E.T).argmax(1)).mean())
    rows.append({"config": name, "file": f.name, "MB": round(f.stat().st_size / 1e6, 1), "cos": round(cos, 4), "same_object": same})
    print(json.dumps(rows[-1]), f"({time.time()-t:.0f}s)", flush=True)
(qs.ROOT / "results/clip_quant_mixed.json").write_text(json.dumps(rows, indent=1))
