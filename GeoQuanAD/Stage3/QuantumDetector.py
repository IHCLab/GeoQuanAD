import torch
import torch.nn as nn
import pennylane as qml
import matplotlib.pyplot as plt
from einops import rearrange

mode = 'Non-Shared'
qubit = 4

class stage3(nn.Module): 
    def __init__(self,dim=64):
        super().__init__()

        assert qubit % 2 ==0, f"Number of qubit should be even !!!"
        self.qubit_num=qubit

        if torch.cuda.is_available():
            self.qml_device = 'default.qubit.torch'
            torch_device    = qml.device(self.qml_device, wires=self.qubit_num,torch_device='cuda')
        else:
            self.qml_device = 'default.qubit'
            torch_device    = qml.device(self.qml_device, wires=self.qubit_num)

        if mode == 'Shared':
            self.layer_num_d = 1
        else:
            self.layer_num_d = dim

        self.QNode        = qml.QNode(self.Quantum_Circuit, torch_device, "torch", diff_method='backprop')
        self.measure_set  = [w for w in range(self.qubit_num)]
        self.p            = nn.Parameter(torch.rand(self.layer_num_d, 4, self.qubit_num) * torch.pi, requires_grad=True)
        self.pp           = nn.Parameter(torch.rand(self.layer_num_d, self.qubit_num, self.qubit_num-1)* torch.pi,requires_grad=True)
    
        self.Classifier   = nn.Sequential(

                                            nn.Linear((self.qubit_num) * dim, dim),
                                            nn.Linear(64, 32),
                                            nn.Sigmoid(),

                                            nn.Linear(32,1))
    def Quantum_Circuit(self,embedding, p, pp): 

        for j in range( self.qubit_num):
            qml.RY(embedding[:,j],wires=j)

        for j in range( self.qubit_num):
            qml.RX(p[:,0,j],wires=j)
            qml.RZ(p[:,1,j],wires=j)
        
        for j in range( self.qubit_num):
            for k in range( self.qubit_num):
                if j<k:
                    qml.CRX(pp[:,j,k-1],wires=[ self.qubit_num-j-1, self.qubit_num-k-1])
                elif j>k:
                    qml.CRX(pp[:,j,k]  ,wires=[ self.qubit_num-j-1, self.qubit_num-k-1])
        
        for j in range( self.qubit_num):
            qml.RX(p[:,2,j],wires=j)
            qml.RZ(p[:,3,j],wires=j)
        
        exp_vals_z = [qml.expval(qml.PauliX(w)) for w in self.measure_set]

        return exp_vals_z
    
    def show_circuit(self):
       
        embedding=torch.rand(self.layer_num_d,self.qubit_num)
        fig,ax=qml.draw_mpl(self.QNN)(embedding,self.p,self.pp)
        plt.show()
        
    def forward(self, x):

        batch_size = x.shape[0]
        device     = x.device
        result     = []

        if mode == 'Shared':
            p  = self.p.expand(x.shape[1], -1, -1)
            pp = self.pp.expand(x.shape[1], -1, -1)

        else:
            p  = self.p
            pp = self.pp

        for i in range(batch_size):
            z = self.QNode(x[i,:,:], p, pp)
            z = torch.stack(z).type('torch.FloatTensor')
            
            result.append(z)

        z = torch.stack(result).type('torch.FloatTensor').to(device)
        z = rearrange(z, 'b c h -> b (c h)').unsqueeze(1)
        z = self.Classifier(z).mean(dim=(-2,-1))

        return z