from _redisconnect import redisconnect
r = redisconnect()

productos = r.lrange("productos:cliente1", 0, -1)
print("Antes:", productos)

# Limpiar la lista
r.delete("productos:cliente1")

# Reinsertar limpiando comillas si las hubiera
for p in productos:
    nombre = p.strip("'\"")
    r.rpush("productos:cliente1", nombre)

print("Después:", r.lrange("productos:cliente1", 0, -1))
