import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

# batch size 조절 - california dataset
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

# 1. 데이터
x, y = fetch_california_housing(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.7, random_state=312,
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("================================================")
print(x_train.dtype)                # torch.float32
print(x_train.shape, y_train.shape) # torch.Size([14447, 8]) torch.Size([14447, 1])
print(x_test.size(), y_test.size()) # torch.Size([6193, 8]) torch.Size([6193, 1])
print(type(x_train))                # <class 'torch.Tensor'>
print(type(y_train))                # <class 'torch.Tensor'>
print("================================================")

################################ torch 데이터셋 만들기 ################################
from torch.utils.data import TensorDataset, DataLoader

################ 1. x와 y 합치기 ################
train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)

################ 2. batch 정의하기 ################
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
test_loader = DataLoader(test_set, batch_size=32, shuffle=True)

# 2. 모델 구성
class Model(nn.Module):
    def __init__(self,  input_dim, output_dim):
        super().__init__()

        self.linear1 = nn.Linear(input_dim, 32)
        self.linear2 = nn.Linear(32, 64)
        self.linear3 = nn.Linear(64, 128)
        self.linear4 = nn.Linear(128, 64)
        self.linear5 = nn.Linear(64, 32)
        self.linear6 = nn.Linear(32, 16)
        self.linear7 = nn.Linear(16, output_dim)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)

        x = self.linear2(x)
        x = self.relu(x)

        x = self.linear3(x)
        x = self.linear4(x)
        x = self.relu(x)

        x = self.linear5(x)
        x = self.linear6(x)
        x = self.relu(x)

        x = self.linear7(x)

        return x
    
model = Model(8, 1).to(DEVICE)

# 3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0009)

def train(model, criterion, optimizer, loader):
    model.train()
    total_loss = 0

    for x_batch, y_batch in loader:

        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

epochs = 1000

for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    print("epochs: {}, loss: {}".format(epoch, loss))

# 4. 평가, 예측
def evaluate(model, criterion, loader):
    model.eval()
    total_loss = 0

    y_predict = []
    y_test2 = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)
            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_test2.append(y_batch)

    y_predict = torch.cat(y_predict, dim=0)
    y_test = torch.cat(y_test2, dim=0)

    return total_loss/len(loader), y_predict.cpu().numpy(), y_test.cpu().numpy()   # 지표는 과제마다 달라서 예측만 넘기고 밖에서 구함

final_loss, y_predict, y_test2 = evaluate(model, criterion, test_loader)
r2 = r2_score(y_test2, y_predict)

print('Final loss: ', final_loss)   # Final loss:  0.31110749316891445
print('R2 score: ', r2)             # R2 score:  0.7739369869232178