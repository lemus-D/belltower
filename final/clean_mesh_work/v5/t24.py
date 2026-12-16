import json,numpy as np
L=json.load(open('t18_loops.json')); 
import collections; c=collections.Counter()
for l in L[3:]:
    z=l['centre'][2]; ch=max(abs(l['centre'][0]),abs(l['centre'][1]))
    k='deck z=0.93' if abs(z-0.93)<0.01 else 'plaza plate z<-0.1' if z<-0.1 else 'balustrade z 0.84-0.86 corners' if 0.83<z<0.87 else 'loggia/arcade z[-0.06,0.52]' if z<0.52 else 'belfry z>3.8' if z>3.8 else 'other z=%.2f'%z
    c[k]+=1
print(c)
