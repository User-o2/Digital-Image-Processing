dic = {2:"2", 5:"5",3:"3",1:"1"}
# a = sorted(dic)
# print(a)
print(dic.items())
c = dict(sorted(dic.items(),key=lambda x:x[1]))
print(c)