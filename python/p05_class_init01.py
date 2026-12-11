# def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ executed")
        print(self.name, "Father")

# aaa = Father()
# TypeError: Father.__init__() missing 1 required positional argument: 'name'
aaa = Father("YH")
'''
Father __init__ executed
YH Father
'''

print("================================")
class Son(Father):
    def __init__(self, name):
        print("Son __init__ started")
        super().__init__(name)
        print("Son __init__ ended")

bbb = Son("ES")
'''
Son __init__ started
Father __init__ executed
ES Father
Son __init__ ended
'''