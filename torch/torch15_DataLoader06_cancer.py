import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
import random
# import warnings
# warnings.filterwarnings('ignore')
##################### 랜덤 고정 #####################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
####################################################

# batch size 조절 - cancer dataset
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state=100,
    stratify=y,
)

scaler = RobustScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)            # 0 또는 1이 아니라 0에서 1사이의 값이므로 float32 사용
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print(x_train.shape, x_test.size())     # torch.Size([512, 1, 10, 3]) torch.Size([57, 1, 10, 3])
print(y_train.shape, y_test.size())     # torch.Size([512, 1]) torch.Size([57, 1])

################################ torch 데이터셋 만들기 ################################
from torch.utils.data import TensorDataset  # x, y 합치기
from torch.utils.data import DataLoader     # batch 정의

################ 1. x와 y 합치기 ################
train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)

print(train_set)        # <torch.utils.data.dataset.TensorDataset object at 0x704553036a50>
print(len(train_set))   # 512
# print(train_set[0])
'''
(tensor([ 0.8721,  0.7361,  0.7930, ... , -0.1728, -0.5886, -0.7163], device='cuda:0'), tensor([0.], device='cuda:0'))
'''
# print(train_set[0][0])  # 첫 번째 데이터의 x    tensor([ 0.8721,  0.7361,  0.7930, ... , -0.1728, -0.5886, -0.7163], device='cuda:0')
# print(train_set[0][1])  # 첫 번째 데이터의 y    tensor([0.], device='cuda:0')

################ 2. batch 정의하기 ################
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=True)
print(train_loader)         # <torch.utils.data.dataloader.DataLoader object at 0x7f7943b96590>
print(len(train_loader))    # 6
# print(train_loader[0])      # TypeError: 'DataLoader' object is not subscriptable
# print(train_loader[0][0])   # TypeError: 'DataLoader' object is not subscriptable

'''
print("================ Iteratable ================")
################ Iterator Data 확인하기 ################
# 1. for문으로 확인
for aaa in train_loader:
    print(aaa)
    break
# 2. next() 사용
bbb = iter(train_loader)
# aaa = bbb.next()
aaa = next(bbb)
print(aaa)

exit()
'''

# 2. 모델 구성
class Model(nn.Module):
# def model(input_dim, output_dim):
    # 사용할 레이어 정의
    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.flatten = nn.Flatten()

        self.linear1 = nn.Linear(input_dim, 100)
        self.linear2 = nn.Linear(100, 200)
        self.linear3 = nn.Linear(200, 100)
        self.linear4 = nn.Linear(100, 50)
        self.linear5 = nn.Linear(50, output_dim)

        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.flatten(x)

        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.linear3(x)
        x = self.relu(x)

        x = self.linear4(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.linear5(x)
        x = self.sigmoid(x)

        return x

model = Model(30, 1).to(DEVICE)

# 3. 컴파일, 훈련
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0003)   # 0.01은 한쪽으로 주저앉음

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

epochs = 200

for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    print('epochs: {}, loss: {}'.format(epoch, loss))

# 4. 평가, 예측
def evaluate(model, criterion, loader):
    model.eval()
    total_loss = 0

    y_predict = []  # y 예측값만 모을 리스트
    y_test2 = []    # y 원값만 모을 리스트

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)
            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_test2.append(y_batch)

    y_predict = torch.cat(y_predict, dim=0)
    y_test2 = torch.cat(y_test2, dim=0)

    return total_loss / len(loader), y_predict, y_test2

final_loss, y_predict, y_test2 = evaluate(model, criterion, test_loader)
print('Final loss: ', final_loss)   # Final loss:  0.1545574814081192

print(y_predict[0]) # tensor([6.3921e-10], device='cuda:0')
print(y_test2[0])   # tensor([0.], device='cuda:0')

y_predict = np.round(y_predict.cpu().numpy())
y_test2 = y_test2.cpu().numpy()

acc = accuracy_score(y_test2, y_predict)
print('accuracy_score: ', acc)  # accuracy_score:  0.9824561403508771