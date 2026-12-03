import math, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Arc, Circle, FancyArrowPatch
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'custom',
  'mathtext.rm':'Liberation Serif','mathtext.it':'Liberation Serif:italic','mathtext.bf':'Liberation Serif:bold'})
W,H=1700,950
fig=plt.figure(figsize=(W/200,H/200),dpi=200); ax=fig.add_axes([0,0,1,1])
ax.set_xlim(0,W); ax.set_ylim(H,0); ax.set_aspect('equal'); ax.axis('off')
fs=15; grey='#555555'; red='#c0282d'
cam=(575,100); ground=870
px,ptop,pbot=1285,615,790; pw=30; yc=(ptop+pbot)/2
# Boden
ax.plot([100,1600],[ground,ground],color='k',lw=1.6)
ax.text(150,912,'Boden',fontsize=fs-1,color=grey,va='center')
# Fahrzeugheck (angedeutet)
ax.add_patch(Rectangle((px+pw,560),300,ground-35-30-560,facecolor='#f1f1f1',edgecolor='#9a9a9a',lw=1.0,zorder=1))
ax.add_patch(Circle((px+pw+210,ground-35),35,facecolor='#e2e2e2',edgecolor='#9a9a9a',lw=1.0,zorder=1))
ax.text(px+pw+215,700,'Fahrzeug',fontsize=fs-2,color='#8a8a8a',ha='center',va='center')
# Kennzeichen
ax.add_patch(Rectangle((px,ptop),pw,pbot-ptop,facecolor='#d0d0d0',edgecolor='k',lw=1.2,zorder=3))
ax.text(px+pw+18,pbot-25,r'$H_{\mathrm{KZ}}$',fontsize=fs+1,va='center',zorder=5)
ax.text(px+15,912,'Kennzeichen',fontsize=fs-1,color=grey,ha='center',va='center')
# Kamera
ax.add_patch(FancyBboxPatch((cam[0]-40,cam[1]-25),80,35,boxstyle='round,pad=0,rounding_size=8',facecolor='#d0d0d0',edgecolor='k',lw=1.2,zorder=4))
ax.text(cam[0],45,'Kamera',fontsize=fs+1,ha='center',va='center')
# Horizontale durch die Kamera
ax.plot([cam[0]+40,850],[cam[1],cam[1]],ls=(0,(5,4)),color=grey,lw=1.1)
# Höhe der Kennzeichenmitte
ax.plot([cam[0],px],[yc,yc],ls=(0,(5,4)),color='#9a9a9a',lw=1.0)
ax.text(cam[0]+15,yc+28,'Höhe der Kennzeichenmitte',fontsize=fs-3,color='#8a8a8a',va='center')
# h
ax.add_patch(FancyArrowPatch((cam[0],cam[1]+12),(cam[0],yc),arrowstyle='<|-|>',mutation_scale=12,color='k',lw=1.1,ls=(0,(5,4)),shrinkA=0,shrinkB=0))
ax.text(cam[0]-45,(cam[1]+yc)/2,r'$h$',fontsize=fs+3,ha='center',va='center')
# Sichtstrahlen
for y in (ptop,pbot):
    ax.plot([cam[0],px],[cam[1],y],color='#8a8a8a',lw=0.9)
ax.plot([cam[0],px],[cam[1],yc],color='k',lw=1.6,zorder=2)
th=math.atan2(yc-cam[1],px-cam[0])
ax.add_patch(Arc(cam,300,300,theta1=0,theta2=math.degrees(th),color='k',lw=1.3))
ax.text(cam[0]+185*math.cos(th/2),cam[1]+185*math.sin(th/2),r'$\theta$',fontsize=fs+3,ha='center',va='center')
mx,my=(cam[0]+px)/2,(cam[1]+yc)/2
ax.text(mx+95,my-55,r'$D\;=\;h\,/\,\sin\,\theta$',fontsize=fs+3,va='center')
# projizierte Höhe
L=(pbot-ptop)*math.cos(th)/2; n=(math.sin(th),-math.cos(th))
a=(px-n[0]*L,yc-n[1]*L); b=(px+n[0]*L,yc+n[1]*L)
ax.plot([a[0],b[0]],[a[1],b[1]],color=red,lw=4,solid_capstyle='butt',zorder=6)
ax.text(b[0]+25,b[1]-28,r'$H_{\mathrm{KZ}}\cdot\cos\,\theta$',fontsize=fs+3,color=red,va='center',zorder=6)
print('theta=%.1f deg, red len=%.1f, plate*cos=%.1f'%(math.degrees(th),math.dist(a,b),(pbot-ptop)*math.cos(th)))
fig.savefig('/home/claude/fig/abb_2_2_schraegblick_v2.png',dpi=200,facecolor='white')
