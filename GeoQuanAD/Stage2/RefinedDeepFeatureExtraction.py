import torch
import torch.nn as nn
from einops import rearrange



class DeepCompression(nn.Module):
    def __init__(self,dim=1,time_len=130):
        super(DeepCompression, self).__init__()

        self.Embedding = nn.Sequential(
            nn.Conv3d(1, dim, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm3d(dim),
            nn.PReLU(),
            nn.Conv3d(dim, dim, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm3d(dim),
            nn.PReLU(),
            nn.Conv3d(dim, dim, kernel_size=3, stride=1, padding=0),
            nn.PReLU(),
            nn.AdaptiveAvgPool3d((64, 64, 64))
        )

        self.stage1 = nn.Sequential(
            nn.Conv3d(dim, dim *2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(dim *2),
            nn.PReLU(),
            nn.Conv3d(dim* 2, dim *2 *2, kernel_size=2, stride=2, padding=0),
            nn.BatchNorm3d(dim *2 *2),
            nn.PReLU()
        )

        self.stage2 = nn.Sequential(
            nn.Conv3d(dim *2 *2, dim*2 *2 *2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(dim *2 *2 *2),
            nn.PReLU(),
            nn.Conv3d(dim *2 *2 *2, dim *2 *2 *2 *2, kernel_size=2, stride=2, padding=0),
            nn.BatchNorm3d(dim*2 *2 *2 *2),
            nn.PReLU()
        )

        self.stage3 = nn.Sequential(
            nn.Conv3d(dim*2 *2 *2 *2, dim *2*2*2*2*2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(dim *2*2*2*2*2),
            nn.PReLU(),
            nn.Conv3d(dim *2*2*2*2*2, 1, kernel_size=2, stride=2, padding=0),
            nn.BatchNorm3d(1),
            nn.PReLU()
        )

        self.stage4 = nn.Sequential(
            nn.Conv3d(time_len, time_len, kernel_size=3, stride=1, padding=1, groups=time_len//10),
            nn.BatchNorm3d(time_len),
            nn.PReLU(),
            nn.Conv3d(time_len, time_len, kernel_size=3, stride=1, padding=1, groups=time_len//10),
            nn.BatchNorm3d(time_len),
            nn.PReLU(),
            nn.Conv3d(time_len, time_len//10, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(time_len//10),
            nn.PReLU(),
            nn.Conv3d(time_len//10, 1, kernel_size=3, stride=1, padding=1),
        )


        

    def forward(self, x,a):
        source   = x.shape[1]
        time_len = a.shape[-1]
        output   = []
        for i in range(source):
            z    = x[:, i, :, :, :].unsqueeze(1)
            z    = self.Embedding(z)
            z    = self.stage1(z)
            z    = self.stage2(z)
            z    = self.stage3(z)
            ab_i = a[:,i,:].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            z    = z.expand(-1,time_len,-1,-1,-1) * ab_i
            z    = self.stage4(z)
           
            output.append(z)
       
        output   = torch.cat(output, dim=1)

        return output

class DeepSpatiotemporalFusion(nn.Module):
    def __init__(self,source):
        super(DeepSpatiotemporalFusion, self).__init__()

        self.CNN_Fusion = nn.Sequential(nn.Conv3d(source, source, kernel_size=2, stride=2, padding=0),
                                        nn.PReLU())

        self.net        = nn.Sequential(nn.Linear(source, 64),
                               nn.PReLU(),
                               nn.Linear(64, 64),
                               nn.PReLU(),
                               nn.Linear(64, 4),)
        
    def forward(self, x):

        x = self.CNN_Fusion(x)
        x = rearrange(x,'b c v h w-> b ( w v h) c')
        x = self.net(x)
        return x