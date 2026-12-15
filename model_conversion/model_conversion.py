import pickle
import torch
import onnx
import tensorrt as trt

# 1. Device Setup and Model Class
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch ONNX export device: {}".format(device))

class SB3Net(torch.nn.Module):
    def __init__(self, cnn_extractor, linear_extractor, vec_extractor, q_net):
        super(SB3Net, self).__init__()
        self.cnn_extractor = cnn_extractor
        self.linear_extractor = linear_extractor
        self.vec_extractor = vec_extractor
        self.q_net = q_net

    def forward(self, img, vec):
        img_f = self.linear_extractor(self.cnn_extractor(img))
        vec_f = self.vec_extractor(vec)
        cat = torch.cat([img_f, vec_f], dim=1)
        pred = self.q_net(cat)
        return pred

# 2. Model Loading
MODEL_PATH = 'sb3net_out_pred.p'
print(MODEL_PATH)
with open(MODEL_PATH, 'rb') as f:
    arch = pickle.load(f)

model = SB3Net(arch.cnn_extractor, arch.linear_extractor, arch.vec_extractor, arch.q_net)
model.to(device).eval()

print("\n" + "="*30)
print("MODEL INSPECTION")
print("="*30)
print(model)

print("Model loaded. Ready for ONNX export.")



# 3. ONNX Export
onnx_path = "sb3net.onnx"
dummy_img = torch.randn(1, 3, 144, 256, device=device)
dummy_vec = torch.randn(1, 12, device=device)
inputs = (dummy_img, dummy_vec)

torch.onnx.export(
        model,
        inputs,
        onnx_path,
        output_names = ["output"],
        verbose = True
)

onnx_model = onnx.load(onnx_path)

# 4. TensorRT Engine
plan_path = "sb3net.plan"
logger = trt.Logger(trt.Logger.WARNING)
explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)

with trt.Builder(logger) as builder, \
        builder.create_network(explicit_batch) as network, \
        trt.OnnxParser(network, logger) as parser, \
        builder.create_builder_config() as config:

        with open(onnx_path, "rb") as f:
                if not parser.parse(f.read()):
                        for i in range(parser.num_errors):
                                print(f"[TRT][Parser] {parser.get_error(i)}")
                        raise RuntimeError("Parsing ONNX failed.")

        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

        engine_bytes = builder.build_serialized_network(network, config)
        if engine_bytes is None:
                raise RuntimeError("Build engine failed.")

        if plan_path:
                with open(plan_path, "wb") as f:
                        f.write(engine_bytes)
        print(f"[OK] Engine saved in: {plan_path}")