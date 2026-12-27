// Three Cauchy-weighted PnP updates, for timing and parity experiments only.
// Input columns: current-frame X,Y,Z [m], earlier image u,v [px], then optional data.
// The pose is a Rodrigues vector followed by translation in metres.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace {
using Vec = double[6];
struct Camera {
    double R[3][3]{}, dR[3][3][3]{};
    explicit Camera(const double *r, bool derivatives) {
        const double t2 = r[0]*r[0]+r[1]*r[1]+r[2]*r[2];
        const double t = std::sqrt(t2);
        const double a = t2 < 1e-6 ? 1 - t2*(1./6 - t2/120) : std::sin(t)/t;
        const double b = t2 < 1e-6 ? .5 - t2*(1./24 - t2/720) : (1-std::cos(t))/t2;
        const double c = t2 < 1e-6 ? 1./6 - t2*(1./120 - t2/5040) : (1-a)/t2;
        const double w[3][3]={{0,-r[2],r[1]},{r[2],0,-r[0]},{-r[1],r[0],0}};
        double J[3][3]{};
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
            const double eye = i==j ? 1. : 0.;
            const double w2 = r[i]*r[j] - eye*t2;
            R[i][j]=eye+a*w[i][j]+b*w2;
            J[i][j]=eye-b*w[i][j]+c*w2;
        }
        if (!derivatives) return;
        // dR/dr_j = R [J_right(r) e_j]_x.
        for(int j=0;j<3;++j) for(int i=0;i<3;++i) {
            const auto& u=R[i];
            auto& v=dR[j][i];
            v[0]=u[1]*J[2][j]-u[2]*J[1][j];
            v[1]=u[2]*J[0][j]-u[0]*J[2][j];
            v[2]=u[0]*J[1][j]-u[1]*J[0][j];
        }
    }
};

inline double dot(const double *a,const float *x) {
    return a[0]*x[0]+a[1]*x[1]+a[2]*x[2];
}
struct System {
    double H[6][6]{}, rhs[6]{};
    double evaluate(const float *p,int n,int step,const double *k,
                    const double *rt,bool normal) {
        Camera cam(rt,normal);
        double total=0;
        for (int i=0;i<n;++i,p+=step) {
            const double z=dot(cam.R[2],p)+rt[5];
            if (!(z>0)) return std::numeric_limits<double>::infinity();
            const double iz=1./z, u=(dot(cam.R[0],p)+rt[3])*iz;
            const double v=(dot(cam.R[1],p)+rt[4])*iz;
            const double ex=p[3]-(k[0]*u+k[2]), ey=p[4]-(k[1]*v+k[3]);
            const double q=(ex*ex+ey*ey)*.25;
            total+=std::log1p(q);
            if(!normal)continue;
            const double weight=1./(1.+q), x=k[0]*iz, y=k[1]*iz;
            Vec a={0,0,0,x,0,-u*x}, b={0,0,0,0,y,-v*y};
            for(int j=0;j<3;++j) {
                const auto& d=cam.dR[j];
                const double dz=dot(d[2],p);
                a[j]=x*(dot(d[0],p)-u*dz);
                b[j]=y*(dot(d[1],p)-v*dz);
            }
            for(int j=0;j<6;++j) {
                const double aw=weight*a[j], bw=weight*b[j];
                rhs[j]+=aw*ex+bw*ey;
                for(int l=0;l<=j;++l)H[j][l]+=aw*a[l]+bw*b[l];
            }
        }
        return total;
    }
    bool delta(Vec& out) const {
        double L[6][6]{};
        for(int i=0;i<6;++i) {
            double y=rhs[i];
            for(int j=0;j<=i;++j) {
                double d=H[i][j];
                for(int l=0;l<j;++l)d-=L[i][l]*L[j][l];
                if(j==i) {
                    d+=1e-6*(1.+H[i][i]);
                    if(!(d>0) || !std::isfinite(d))return false;
                    L[i][j]=std::sqrt(d);
                } else {
                    L[i][j]=d/L[j][j];
                    y-=L[i][j]*out[j];
                }
            }
            out[i]=y/L[i][i];
        }
        for(int i=5;i>=0;--i) {
            double y=out[i];
            for(int j=i+1;j<6;++j)y-=L[j][i]*out[j];
            out[i]=y/L[i][i];
            if(!std::isfinite(out[i]))return false;
        }
        return true;
    }
};
} // namespace

// Caller supplies n contiguous float32 rows with stride float elements,
// k = [fx,fy,cx,cy] and a writable double[6]. Returns accepted steps or -1.
extern "C" int refine3(const float *p,int n,int stride,const double *k,double *rt) {
    if (!p || !k || !rt || n<6 || stride<5 || k[0]<=0 || k[1]<=0) return -1;
    System sys;
    double cost=sys.evaluate(p,n,stride,k,rt,true);
    if (!std::isfinite(cost))return -1;
    int accepted=0;
    for(int iter=0;iter<3;++iter) {
        Vec dx{},trial{};
        if(!sys.delta(dx))break;
        for (int j=0;j<6;++j)trial[j]=rt[j]+dx[j];
        System next;
        const double loss=next.evaluate(p,n,stride,k,trial,iter<2);
        if(!(loss<cost))break;
        ++accepted;
        std::copy(trial,trial+6,rt);
        cost=loss;
        sys=next;
    }
    return accepted;
}
