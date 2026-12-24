"""Localise the two halves of the joint, including partial occlusion."""
import numpy as np
import cv2
from vision import Z,lookup,direction,grid


def red(rgb):
    r,g,b=cv2.split(rgb.astype("f"))
    return np.clip(np.minimum((r-1.42*g-7)/.4,(r-1.50*b-7)/.6)/np.maximum(r,85),0,1)


def slant(r):
    return max(np.arctan2(s,r+h)+np.arccos(r/np.hypot(s,r+h))
               for s,h in [(.0066,.00756),(.00628,.00788)])


def pole(views,p):
    # A resting sphere and the rim touch the same plane. For each azimuth
    # sample the red cylinder, omitting points hidden by the sphere itself.
    r=p[2];theta=slant(r);a=np.arange(180)*np.pi/90
    d=direction(a);u=d*np.sin(theta)-Z*np.cos(theta)
    tangent=np.cross(Z,d)
    axis=np.cross(u,tangent)
    points=p+u[:,None]*(r+np.array([.002,.004,.006,.0078]))[:,None]
    total=0
    for c in views:
        img,off=c.crop(p,int(1.7*c.K[0,0]*r/max(.1,np.linalg.norm(c.o-p)))+15)
        if not img.size: continue
        mask=red(img)
        v=c.o-p;v/=np.linalg.norm(v)
        # Cross-section in the image of the cylinder.
        side=np.cross(u,v); side/=np.maximum(.001,np.linalg.norm(side,axis=1,keepdims=True))
        front=np.cross(side,u)
        s=np.array([-.005,0,.005,-.009,.009])
        sample=points[:,:,None,:]+side[:,None,None]*s[:,None]+front[:,None,None]*np.sqrt(np.maximum(0,.0066**2-s[:,None]**2))
        x=sample-p
        # Ray/sphere visibility, accounting for finite camera distance
        rays=sample-c.o;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
        gap=np.sum(x*x,axis=-1)-np.maximum(0,np.sum(rays*x,axis=-1))**2-r*r
        visible=np.clip(.5+gap/(.004*r),0,1)
        value=lookup(mask,c.project(sample)-off)*visible
        total=total+value[:,:,:3].mean((1,2))-.72*value[:,:,3:].mean((1,2))
    j=np.argmax(total)
    return a[j],total[j],total


def sites(top):
    for r,h,n in [(.231,.128,7),(.184,.280,5),(.137,.432,4)]:
        for a in np.linspace(-.09,np.pi+.09,n):
            yield top*[1,1,0]+direction(a)*r+Z*h


def sockets(views,top):
    found=[]
    for p in sites(top):
        p=p+[0,.00060,.0046]
        # Prior from rough tree dimensions, then refine by triangulation.
        A=np.eye(3)*.10; b=A@p; confidence=0
        for c in views:
            if (p-c.o)@c.R[:,2]<.15:continue
            img,off=c.crop(p,64)
            if not img.size:continue
            m=red(img)
            uv=c.project(p)-off
            size=c.K[0,0]/np.linalg.norm(p-c.o)
            y,x=np.nonzero(m>.18)
            weight=m[y,x]*((x-uv[0])**2+(y-uv[1])**2<(.017*size)**2)
            count=weight.sum()/size**2
            if count<.000015:continue
            center=np.average(np.stack([x,y],1),axis=0,weights=weight)+off
            v=c.intersect(center,p[2])-c.o;v/=np.linalg.norm(v)
            score=min(1.,count/.000115)
            w=(np.eye(3)-np.outer(v,v))*score
            A+=w; b+=w@c.o; confidence+=score
        if confidence>.32:
            found.append((np.linalg.solve(A,b)-.0046*Z,confidence))
    return found
