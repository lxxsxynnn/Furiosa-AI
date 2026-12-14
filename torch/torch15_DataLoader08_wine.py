import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
import random
##################### 랜덤 고정 #####################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
####################################################

# batch size 조절 - wine dataset
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
datasets = load_wine()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, shuffle=True, random_state=100,
    stratify=y,
)

scaler = RobustScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).reshape(-1, 1, 13).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).reshape(-1, 1, 13).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)   # unsqueeze 없이 1차원 그대로 - 2차원으로 넣으면 multi-target not supported
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)

print(x_train.shape, x_test.shape)      # torch.Size([142, 1, 13]) torch.Size([36, 1, 13])
print(y_train.size(), y_test.size())    # torch.Size([142]) torch.Size([36])

################################ torch 데이터셋 만들기 ################################
from torch.utils.data import TensorDataset, DataLoader

train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)

train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=True)

# 2. 모델 구성
class Model(nn.Module):
# def model(input_dim, output_dim):
    # 사용할 레이어 정의
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # super(Model, self).__init__()
        self.conv1d = nn.Conv1d(input_dim, 100, 3)   # (입력 채널, 출력 채널, kernel_size)
        self.linear1 = nn.Linear(1100, 20)   # 채널 100 x 길이 11
        self.linear2 = nn.Linear(20, 20)
        self.linear3 = nn.Linear(20, 20)
        self.linear4 = nn.Linear(20, output_dim)
        self.flatten = nn.Flatten()
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.1)

    # 모델 구성
    def forward(self, x):
        x = self.conv1d(x)
        x = self.flatten(x)   # (N, 100, 11) > (N, 1100)
        x = self.linear1(x)
        x = self.relu(x)

        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.relu(x)

        x = self.dropout1(x)

        x = self.linear3(x)
        x = self.relu(x)

        x = self.dropout2(x)

        x = self.linear4(x)
        return x

model = Model(1, 3).to(DEVICE)   # 입력은 채널 수, 출력은 클래스 수
# NotImplementedError: Module [Model] is missing the required "forward" function
# RuntimeError: Expected all tensors to be on the same device, but got mat1 is on cuda:0, different from other tensors on cpu (when checking argument in method wrapper_CUDA_addmm)

# 3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()   # Sparse Categorical Cross Entropy + Softmax + 원핫
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, loader):
    # model.train()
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
    y_test2 = torch.cat(y_test2, dim=0)

    return total_loss / len(loader), y_predict.cpu().numpy(), y_test2.cpu().numpy()

final_loss, y_predict, y_test2 = evaluate(model, criterion, test_loader)
print('Final loss: ', final_loss)   # Final loss:  0.006880553904920816

y_predict = np.argmax(y_predict, axis=1)
acc = accuracy_score(y_test2, y_predict)
print('accuracy_score: ', acc)  # accuracy_score: 1.0