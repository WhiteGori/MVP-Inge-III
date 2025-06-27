import redis

def redisconnect():
    return redis.Redis(
        host="redis-14310.c61.us-east-1-3.ec2.redns.redis-cloud.com",
        port=14310,
        password="T0fYJ5dOBkitbKNSMpDDR8NxAf4D3deg",
        decode_responses=True
    )
