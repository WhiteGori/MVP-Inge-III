'''
from _redisconnect import redisconnect

r = redisconnect()
r.set("prueba", "funciona")
print(r.get("prueba"))  # Debería imprimir: funciona
'''
from _redisconnect import redisconnect
r = redisconnect()

print(r.lrange("productos:cliente1", 0, -1))

