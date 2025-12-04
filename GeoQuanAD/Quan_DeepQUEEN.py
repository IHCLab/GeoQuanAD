import torch
import torch.nn as nn
from Stage2.RefinedDeepFeatureExtraction import*
from Stage3.QuantumDetector import*



class QUEEN(nn.Module):
    def __init__(self, source=10, dim=2,TimeLength=130):
        super().__init__()
        self.Stage2_CNN3D = DeepCompression(dim=dim,time_len=TimeLength)
        self.Stage2_Fusion = DeepSpatiotemporalFusion(source)
        self.Stage3=stage3()
        self.sig = nn.Sigmoid()
    def forward(self, x, a):
        x = self.Stage2_CNN3D(x, a)
        x = self.Stage2_Fusion(x)
        x = self.Stage3(x)
        return x if self.training else self.sig(x)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Batchsize=4
    TimeLength = 130
    Source_Number = 10
    Brain_height = 91
    Brain_width = 109
    Brain_length = 91
    print(f"\n==== Testing ====")
    model = QUEEN(source=Source_Number, dim=2,TimeLength=TimeLength).to(device)
    model.eval()

    brain_cubes = torch.randn(Batchsize, Source_Number, Brain_height, Brain_width, Brain_length).to(device)
    abun_cubes = torch.randn(Batchsize, Source_Number, TimeLength).to(device)
    output = model(brain_cubes, abun_cubes)
    print("Output shape:", output.shape)