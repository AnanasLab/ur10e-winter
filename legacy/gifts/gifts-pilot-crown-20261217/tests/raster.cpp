#include <algorithm>
#include <cmath>
using namespace std;
// Perspective-correct local CPU pass. Records hold screen x,y,depth,u,v.
extern "C" void draw(int W,int H,float *buf,float *depth,int N,const float *t,
                     const float *colors,int w,int h,const unsigned char *tex){
 for(int i=0;i<N;i++,t+=15,colors+=3){
  auto a=t,b=t+5,c=t+10;
  if(min({a[2],b[2],c[2]})<=.008f)continue;
  int l=max(0,(int)ceil(min({a[0],b[0],c[0]}))),r=min(W-1,(int)floor(max({a[0],b[0],c[0]})));
  int lo=max(0,(int)ceil(min({a[1],b[1],c[1]}))),hi=min(H-1,(int)floor(max({a[1],b[1],c[1]})));
  if(r<l||hi<lo)continue;
  float det=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
  if(abs(det)<1e-7f)continue;
  for(int y=lo;y<=hi;y++)for(int x=l;x<=r;x++){
    float s=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/det;
    float p=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/det;
    float q=1-s-p;
    if(min({s,p,q})<-.00001f)continue;
    int j=y*W+x;
    s/=a[2];p/=b[2];q/=c[2];
    float z=1/(s+p+q);
    if(z>=depth[j])continue;
    depth[j]=z;
    if(w){
     float u=(s*a[3]+p*b[3]+q*c[3])*z,v=(s*a[4]+p*b[4]+q*c[4])*z;
     int k=((int((1-v)*h)%h+h)%h*w+(int(u*w)%w+w)%w)*3;
     for(int d=0;d<3;d++)buf[j*3+d]=tex[k+d]*colors[d];
    }else for(int d=0;d<3;d++)buf[j*3+d]=colors[d];
  }
 }
}
