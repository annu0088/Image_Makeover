import torch

print("PyTorch Installed Successfully!")
print("Version:", torch.__version__)
x = torch.tensor([10, 20, 30])
print("Tensor:", x)
print('device:', x.device)
print('gpu available:', torch.cuda.is_available())
device='cuda' if torch.cuda.is_available() else 'cpu'
print('device:',device)
x = x.to(device)
print(x)
print( x.device)
a=torch.tensor([[1, 2 ],[3,4]])
b=torch.tensor([5, 6])
c=a+b
print(c)




# model input
#[B,C,H,W] = [1,3,224,224]=>batch size=1, channel=3, height=224, width=224
a = torch.randn(1, 3, 224, 224)
print(a.shape)
b=a.reshape(1, 3, -1)
print(b.shape)

#permute->help in broadcasting 
b=a.permute(0, 2, 3, 1)


# gradient cal
#AutoGrad:computation graph,backpropagation,gradient descent,no_grad,detach()
a=torch.tensor(2.0,requires_grad=True)
b=torch.tensor(3.0,requires_grad=True)
z=a**2+3*b
out=2.0*z
out.backward()
print(out)

a.grad
print(a.grad)
b.grad
print(b)
z=a**2+3*b
out=2.0*z
out.backward()
print(out)
a.grad
print(a.grad)
b.grad
print(b)



# no_grad use only test time, no need to calculate gradient
# gredient use for weight update

with torch.no_grad():
  pre =a**2+3*b
print(pre)
    
    
    




#which type of layer provid pytorch
import torch.nn as nn
# print(dir(nn))
# print(dir(nn.Module))
# print(dir(nn.ModuleList))
conv=nn.Conv2d(in_channels=3,out_channels=64, kernel_size=3, stride=1, padding=1)
x=torch.randn(1,3,256,256)
out=conv(x)
print('input shap:',x.size())
print('output shape:',out.size())
# make a simple NN;
class CNNNet(nn.Module):
    def __init__(self):
      
        super().__init__()
        self.net=nn.Sequential(
          nn.Conv2d(in_channels=3,out_channels=64, kernel_size=3, stride=1, padding=1),
          nn.ReLU(),
          nn.Conv2d(in_channels=64,out_channels=128, kernel_size=3, stride=1, padding=1),
          nn.ReLU(),
          nn.Flatten(),
          nn.Linear(in_features=128*224*224, out_features=10)
        )
    def forward(self,x):
        return self.net(x)
model=CNNNet()
print("model",model)


x=torch.randn(1,3,224,224)
out=model(x)
print(out.shape)


# pytorch provides a dataset
from torchvision import datasets
dir(datasets)
# domload the dataset
#datasets.MNIST(root='./data',train=True,download=True)


#pytorch provides Optimizer to update the weight of the model
import torch.optim as optim
print(dir(optim))