import pickle
with open("dana_map.pkl","rb") as f:
    env_data = pickle.load(f)
print(env_data)
print(env_data.keys())
print("Map shape:", env_data["map"].shape)
print("RCV location:", env_data["rcv_location"])
print("Target location:", env_data["target_location"])

import numpy as np
from scipy.ndimage import zoom
#scale=0.02
original_map=env_data["map"]
#resized_map=zoom(original_map,scale,order=0)
#Resize coordinates
rcv_y, rcv_x=env_data["rcv_location"]
target_y, target_x=env_data["target_location"]

#resized_rcv= (int(rcv_y*scale), int(rcv_x*scale))
#resized_target=(int(target_y*scale), int(target_x *scale))

#env_data["map"]=resized_map
#env_data["rcv_location"]=resized_rcv
#env_data["target_location"]=resized_target

with open("dana_map_resized.pkl","wb") as f:
    pickle.dump(env_data,f)

print(env_data)
print(env_data.keys())
print("Map shape:", env_data["map"].shape)
print("RCV location:", env_data["rcv_location"])
print("Target location:", env_data["target_location"])
