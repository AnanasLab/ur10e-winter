// Sorbonne simulator. Each interval includes the six joints and the coupled 2F-140 drive.
// Matrices are 3x4 row-major. Use the same convex geoms and MuJoCo distance routine as StandProbe.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <array>
#include <vector>
#include <utility>
using namespace std;
struct T {double a[3][4];};
static T mult(const T&A,const T&B){
    T o;
    for(int k=0;k<3;k++){
        for(int j=0;j<4;j++)o.a[k][j]=A.a[k][0]*B.a[0][j]+A.a[k][1]*B.a[1][j]+A.a[k][2]*B.a[2][j];
        o.a[k][3]+=A.a[k][3];
    }return o;
}
struct Box{ double lo[3],hi[3]; };
struct Node{Box b;int l=-1,r=-1,g=-1;};
struct Link {int p; int index; T pose; double axis[3],ratio;};
struct Arm {int link;T local; double r[7];};
struct Trial {
    mjModel* m; mjData* d;
    int start,narm;
    vector<Node> tree;
    vector<Box> boxes;
    vector<pair<int,int>> pairs;
    vector<int> ids;
    double x[7],delta[7],margin,selfmargin;
    int calls,exact,why,ia,ib;
    double minStand,minSelf,closest,low,high;
    bool record;
    Link links[32]; Arm geom[48]; int nb;
    void box(int i){
        const double *a=m->geom_aabb+6*i,*r=d->geom_xmat+9*i,*p=d->geom_xpos+i*3;
        for(int j=0;j<3;j++,r+=3){
            double v=p[j]+r[0]*a[0]+r[1]*a[1]+r[2]*a[2];
            double h=abs(r[0])*a[3]+abs(r[1])*a[4]+abs(r[2])*a[5];
            boxes[i].lo[j]=v-h;boxes[i].hi[j]=v+h;
        }
    }
    int build(int begin,int end){
        int root=tree.size();tree.emplace_back();
        Box b=boxes[ids[begin]];
        for(int j=begin+1;j<end;j++){
            auto &o=boxes[ids[j]];
            for(int k=0;k<3;k++){b.lo[k]=min(b.lo[k],o.lo[k]);b.hi[k]=max(b.hi[k],o.hi[k]);}
        }
        tree[root].b=b;
        if(end-begin==1){tree[root].g=ids[begin];return root;}
        int k=0;for(int j=1;j<3;j++)if(b.hi[j]-b.lo[j]>b.hi[k]-b.lo[k])k=j;
        int mid=(begin+end)/2;
        nth_element(ids.begin()+begin,ids.begin()+mid,ids.begin()+end,[&](int a,int b){return boxes[a].lo[k]+boxes[a].hi[k]<boxes[b].lo[k]+boxes[b].hi[k];});
        int l=build(begin,mid),r=build(mid,end);
        tree[root].l=l;tree[root].r=r;return root;
    }
    Trial(mjModel*M,mjData*D,int st,int np,const int*id,const double*ff,int bodies,const double*gg):m(M),d(D),start(st){
        nb=bodies;
        narm=m->ngeom-start; boxes.resize(m->ngeom);
        for(int j=0;j<np;j++)pairs.emplace_back(id[2*j],id[2*j+1]);
        for(int i=0;i<start;i++){box(i);ids.push_back(i);}
        for(int k=0;k<nb;k++,ff+=18){
            auto& L=links[k];L.p=int(ff[0]);L.index=int(ff[1]);L.ratio=ff[2];
            memcpy(&L.pose,ff+3,sizeof(T));memcpy(L.axis,ff+15,3*sizeof(double));
        }
        for(int a=0;a<narm;a++,gg+=20){
            auto& e=geom[a];e.link=int(gg[0]);memcpy(&e.local,gg+1,sizeof(T));memcpy(e.r,gg+13,7*sizeof(double));
        }
        build(0,start);
    }
    // Bound the Cartesian speed throughout each constant joint-velocity
    // interval, including every future interval of the coordinated brake.
    // The error of endpoint interpolation of velocity is <= h^2 sup|p'''|/8.
    // Each translated vector has third derivative bounded by its length
    // times the cube of the sum of absolute upstream rotation rates.
    bool admissible(const double* q,const double* u,int tip,double h,double brake,double vmax){
        double peak=0;
        for(int i=0;i<6;i++)peak=max(peak,abs(u[i]));
        if(peak==0)return true;
        double jerk=0,omega=0;
        for(int i=0;i<=tip;i++){
            const Link &l=links[i];
            const T& t=l.pose;
            double length=sqrt(t.a[0][3]*t.a[0][3]+t.a[1][3]*t.a[1][3]+t.a[2][3]*t.a[2][3]);
            jerk+=length*omega*omega*omega;
            if(l.index>=0)omega+=abs(u[l.index]);
        }
        // dp/ds on q(s) = q + s*u, computed by forward propagation.
        auto speed=[&](double s){
            T t=links[0].pose;
            double w[3]{},v[3]{};
            for(int i=1;i<=tip;i++){
                const Link& l=links[i];
                T base=mult(t,l.pose);
                for(int k=0;k<3;k++){
                    int a=(k+1)%3,b=(k+2)%3;
                    v[k]+=w[a]*(base.a[b][3]-t.a[b][3])-w[b]*(base.a[a][3]-t.a[a][3]);
                }
                if(l.index<0){t=base;continue;}
                double speed=u[l.index],angle=q[l.index]+s*speed;
                double c=cos(angle),sn=sin(angle);
                T r{};
                const double* z=l.axis;
                for(int k=0;k<3;k++){
                    for(int j=0;j<3;j++){
                        w[k]+=base.a[k][j]*z[j]*speed;
                        r.a[k][j]=z[k]*z[j]*(1-c);
                    }
                    r.a[k][k]+=c;
                    r.a[k][(k+1)%3]-=sn*z[(k+2)%3];
                    r.a[k][(k+2)%3]+=sn*z[(k+1)%3];
                }
                t=mult(base,r);
            }
            return sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
        };
        double s=0,before=speed(0.);
        for(int i=0;i*h*brake<peak;i++){
            double scale=1-i*h*brake/peak;
            if(before*scale>vmax)return false;
            s+=scale*h;
            double after=speed(s);
            if(max(before,after)*scale+jerk*h*h*scale*scale*scale/8>vmax)return false;
            before=after;
        }
        return true;
    }
    void place(double u){
        T fk[32];
        for(int j=0;j<nb;j++){
            auto& l=links[j];
            T base=l.p<0 ? l.pose : mult(fk[l.p],l.pose);
            if(l.index<0){fk[j]=base;continue;}
            const double q=l.ratio*(x[l.index]+u*delta[l.index]),c=cos(q),s=sin(q);
            const double* v=l.axis;T rot{};
            for(int k=0;k<3;k++){
                for(int l=0;l<3;l++)rot.a[k][l]=v[k]*v[l]*(1-c);
                rot.a[k][k]+=c;
                rot.a[k][(k+1)%3]-=s*v[(k+2)%3];
                rot.a[k][(k+2)%3]+=s*v[(k+1)%3];
            }
            fk[j]=mult(base,rot);
        }
        for(int a=0;a<narm;a++){
            T w=mult(fk[geom[a].link],geom[a].local);
            int i=start+a;
            for(int k=0;k<3;k++){
                d->geom_xpos[i*3+k]=w.a[k][3];
                memcpy(d->geom_xmat+i*9+3*k,w.a[k],3*sizeof(double));
            }
            box(i);
        }
    }
    static bool near(const Box&a,const Box&b,double r){
        for(int j=0;j<3;j++)if(a.lo[j]-b.hi[j]>r || b.lo[j]-a.hi[j]>r)return false;
        return true;
    }
    // Returns 0 = entire interval clear, 1 = split, 2 = blocked or unresolved.
    int test(int i,int j,double r,double eps){
        exact++;
        double v=mj_geomDistance(m,d,i,j,r+eps+1e-7,nullptr);
        if(record){
            if(j<start)minStand=min(minStand,v);
            else minSelf=min(minSelf,v);
            if(v<closest){closest=v;ia=i;ib=j;}
            return 0;
        }
        if(!isfinite(v)||v<=r){why=(j<start?1:2);ia=i;ib=j;return 2;}
        if(v>r+eps)return 0;
        if(eps<1.e-8){why=3;ia=i;ib=j;return 2;}
        return 1;
    }
    int stand(int i,int k,double eps){
        auto &o=tree[k];
        if(!near(boxes[i],o.b,margin+eps+1e-7))return 0;
        if(o.g>=0)return test(i,o.g,margin,eps);
        int a=stand(i,o.l,eps);
        if(a==2)return a;
        return max(a,stand(i,o.r,eps));
    }
    int check(double mid,double h){
        ++calls;place(mid);
        int z=0;
        double bound[48][8]{};
        for(int a=0;a<narm;a++){
            for(int k=6;k>=0;k--)bound[a][k]=bound[a][k+1]+geom[a].r[k]*abs(delta[k])*h;
            z=max(z,stand(start+a,0,bound[a][0]));
            if(z==2)return z;
        }
        for(auto [i,j]:pairs){
            int a=i-start,b=j-start;
            // Each common arm joint rigidly rotates both shapes, so only downstream
            // motion contributes. The two finger branches can move in opposite directions.
            double e=bound[a][6]+bound[b][6];
            for(int k=0;k<6;k++){
                double ra=geom[a].r[k],rb=geom[b].r[k];
                if(ra==0||rb==0)e+=(ra+rb)*abs(delta[k])*h;
            }
            if(near(boxes[i],boxes[j],selfmargin+e+1.e-7))z=max(z,test(i,j,selfmargin,e));
            if(z==2)return z;
        }
        return z;
    }
    bool certify(double mid,double h){
        if(calls>=256){why=4;return false;}
        int r=check(mid,h);
        if(r!=1)return r==0;
        return certify(mid+h*.5,h*.5)&&certify(mid-h*.5,h*.5);
    }
    void run(const double*from,const double*to,double margin_,double self_,int mode,double*out){
        calls=exact=why=0;ia=ib=-1;record=mode==-1;
        margin=margin_;selfmargin=self_;minStand=margin;minSelf=selfmargin;closest=max(margin,selfmargin);
        for(int k=0;k<7;k++){x[k]=from[k];delta[k]=to[k]-from[k];}
        if(record)check(0,0);
        else certify(.5,.5);
        out[0]=why;out[1]=calls;out[2]=exact;out[3]=ia;out[4]=ib;out[5]=minStand;out[6]=minSelf;
    }
};
extern "C" {
Trial* initialize(mjModel*m,mjData*d,int st,int n,const int*p,const double*f,int nb,const double*gg){
    return new Trial(m,d,st,n,p,f,nb,gg);
}
void evaluate(Trial*t,const double*from,const double*to,double margin,double self_,int mode,double*out){
    t->run(from,to,margin,self_,mode,out);
}
int cartesian(Trial*t,const double*q,const double*u,int tip,double h,double brake,double limit){
    return t->admissible(q,u,tip,h,brake,limit);
}
void release(Trial*t){delete t;}
}
