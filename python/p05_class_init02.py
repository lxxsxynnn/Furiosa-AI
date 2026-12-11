# def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ executed")
        print(self.name, "Father")
    c = 4

aaa = Father("YH")

print("================================")
# Father.c + Son.d 출력되게 하기
class Son(Father):
    def __init__(self, name):
        print("Son __init__ started")
        super().__init__(name)
        print("Son __init__ ended")
        print('c + d = ', super().c + self.d)
        print('c + d = ', self.c + self.d)
    d = 5

bbb = Son("ES")
print(bbb.d)
print(Son.d)

print(aaa.c)
print(Father.c)
print(bbb.c)
print(Son.c)

print(bbb.d + super(Son, bbb).c)