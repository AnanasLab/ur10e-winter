// Extend the existing guard without changing the shared Gifts library.
// The arm and the finger drive can run at different rates. Certify the
// Cartesian product of a joint interval and a drive interval. Trial::check
// uses absolute per-joint displacement bounds before its distance tests.
#include "../../sorbonne_control/guard.cpp"

static bool sweep(Trial &t, const double *a, const double *b,
                  double s, double h, double m, double r, double scale) {
    if (t.calls >= 512) return false;
    for (int j=0; j<6; ++j) {
        t.x[j] = a[j] + s*(b[j]-a[j]);
        t.delta[j] = h*(b[j]-a[j]);
    }
    t.x[6] = m;
    t.delta[6] = r;
    int result = t.check(0.,1.);
    if (result != 1) return result == 0;
    if (r > h*scale) {
        r *= .5;
        return sweep(t,a,b,s,h,m-r,r,scale) && sweep(t,a,b,s,h,m+r,r,scale);
    }
    h *= .5;
    return sweep(t,a,b,s-h,h,m,r,scale) && sweep(t,a,b,s+h,h,m,r,scale);
}

extern "C" int aperture(Trial *t, const double *a, const double *b,
                        double lo, double hi, double margin, double self) {
    t->calls=t->exact=t->why=0;
    t->record=false;
    t->margin=margin;
    t->selfmargin=self;
    double scale=0;
    for(int i=0;i<6;++i) scale+=abs(b[i]-a[i]);
    return sweep(*t,a,b,.5,.5,(hi+lo)/2.,(hi-lo)/2.,scale);
}
