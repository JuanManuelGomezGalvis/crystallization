// Approximate screening RHS for Group 3 only. Reported outputs always come
// from run_mivm_pilot.py. Three quadrature nodes and 15 states are fixed.
// Concentrations are in mol/L. m_j is scaled by 1e10 * (1e-6)^j.
// The function receives contiguous double arrays from _mivm_screen.py.
// NMC811, 298 K, flow fractions 1/4, 1/4, 1/2, default constant micromixing.
// Build with g++ and LP64 LAPACK in the opt-in search, never during replay.
#include <cmath>
#include <algorithm>
using namespace std;
extern "C" void dstev_(const char*,int*,double*,double*,double*,int*,double*,int*);
constexpr double kw=1e-14, kb=1.584893192461114e-5, ln10=2.302585092994046;
const double ymet[]={.8,.1,.1};
const double B[]={-.08,-.097,-.085,.0747,.054,.0605};
const double E[]={.00524,.00599,.00498};
const double Bs[]={.1056,.1226,.1244};
double sq(double x){return x*x;}
// Eliminate OH via charge balance. Solve free ammonia by a safeguarded
// scalar Newton iteration, then evaluate the Bromley activity correction.
double supersat(const double* c,const double* kn){
    double msum=c[0]+c[1]+c[2], q=c[4]+2*(msum-c[5]);
    double left=0,right=c[3],u=right*.3,freeM[3],oh=0,nh=0;
    for(int it=0;it<55;it++){
        double root=sqrt(q*q+4*(kw+kb*u));
        oh=q>=0?.5*(q+root):2*(kw+kb*u)/(root-q);
        nh=kb*u/oh;
        double res=u+nh-c[3], deriv=1+kb/oh*(1-nh/root);
        for(int i=0;i<3;i++){
            double den=1,first=0,second=0,up=u;
            for(int j=1;j<=6;j++,up*=u){
                double t=kn[6*i+j-1]*up;
                den+=t;first+=j*t;second+=j*j*t;
            }
            freeM[i]=c[i]/den;
            res+=freeM[i]*first;
            deriv+=freeM[i]*(second-first*first/den)/u;
        }
        if(fabs(res)<1e-13*c[3])break;
        if(it==54)return NAN;
        if(res<0)left=u;else right=u;
        double next=u-res/deriv;
        u=next>left&&next<right?next:.5*(left+right);
    }
    double cats[]={c[0],c[1],c[2],c[4],nh,kw/oh};
    double I=.5*(4*(msum+c[5])+c[4]+nh+kw/oh+oh);
    double sqi=sqrt(I),debye=.511*sqi/(1+sqi),fa=0,fc=0,logm=0;
    for(int i=0;i<6;i++){
        double z=i<3?2:1, f=(.06+.6*B[i])*z*I/sq(1+1.5*I/z)+B[i]*I;
        fa+=sq(z+1)*cats[i]/(4*I)*f;
        if(i<3){
            double fs=(.06+.6*Bs[i])*4*I/sq(1+1.5*I/4)+Bs[i]*I-70*E[i]*sqi*(1-exp(-70*sqi));
            fc+=ymet[i]*(4*c[5]*fs+2.25*oh*f)/I;
            logm+=ymet[i]*log(freeM[i]);
        }
    }
    return exp((logm+2*log(oh)+ln10*(.8*15.22+.1*12.70+.1*14.89-6*debye+fc+2*fa))/3);
}
// Invert six moments using the tridiagonal Jacobi matrix. Fall back to
// fewer nodes for degenerate moment vectors. LAPACK returns sorted nodes.
int invert(const double* m,double* x,double* w) {
    if(!(m[0]>0 && m[1]>0))return 0;
    int n=1;
    x[0]=m[1]/m[0];
    double h[4],off[2]={},V[9]={},tmp[8];
    for(int i=0;i<4;i++)h[i]=m[i+2]-x[0]*m[i+1];
    if(h[0]>0){
        double b=h[0]/m[0], a=h[1]/h[0]-x[0],z=a-b/x[0];
        if(z>0){
            x[1]=a;off[0]=sqrt(b);n=2;
            double d=h[2]-a*h[1]-b*m[2];
            if(d>0){
                double a2=(h[3]-a*h[2]-b*m[3])/d-h[1]/h[0],b2=d/h[0];
                if(a2>b2/z){x[2]=a2;off[1]=sqrt(b2);n=3;}
            }
        }
    }
    if(n==1){w[0]=m[0];return 1;}
    int info=0;
    dstev_("V",&n,x,off,V,&n,tmp,&info);
    if(info)return -1;
    for(int i=0;i<n;i++)w[i]=sq(V[n*i])*m[0];
    return n;
}
// Turbulence profile memory layout: [t0,...,tn-1, value0,...,valuen-1].
double interp(double t,const double* tvec,int n){
    auto p=upper_bound(tvec,tvec+n,t);
    int i=p-tvec;
    if(i==0)return tvec[n];
    if(i>=n)return tvec[2*n-1];
    double f=(t-tvec[i-1])/(tvec[i]-tvec[i-1]);
    return (1-f)*tvec[n+i-1]+f*tvec[n+i];
}
// y[0:3] feed fractions, y[3:9] mixed solutes, y[9:15] weighted moments.
// a contains converted kinetics and the metal feed concentration.
extern "C" int rhs(double t,const double *y,double *dy,const double *a,const double *e,int ne,const double *k,int nk,const double *kn){
    double eps=interp(t,e,ne),gam=.5*eps/interp(t,k,nk);
    double p=1-(y[0]+y[1]+y[2]), C=a[7];
    for(int i=0;i<3;i++)dy[i]=-gam*y[i]*(1-y[i]);
    for(int i=0;i<3;i++)dy[3+i]=-dy[0]*C*ymet[i];
    dy[6]=-dy[1]*.5*C;dy[7]=-dy[2]*C;dy[8]=-dy[0]*C;
    double *dm=dy+9; const double *m=y+9;
    fill(dm,dm+6,0.);
    if(p<=0)return 0;
    double c[6];
    for(int i=0;i<6;i++){c[i]=y[i+3]/p;if(c[i]<=0)return 0;}
    double S=supersat(c,kn);
    if(!isfinite(S))return 1;
    if(S<=1)return 0;
    double logsq=sq(log(S)),G=a[4]*(S-1),J=(a[0]*exp(-a[1]/logsq)+a[2]*exp(-a[3]/logsq))*p;
    for(int j=0;j<6;j++,J*=.001)dm[j]=J+(j?j*G*m[j-1]:0.);
    double x[3],w[3];
    int n=invert(m,x,w);if(n<0)return 2;
    // Binary aggregation. Skip order three to preserve solid volume exactly.
    double eff=a[6]*pow(eps,.75)/G, turbulent=a[5]*sqrt(eps);
    for(int i=0;i<n;i++)for(int j=0;j<=i;j++){
        double l=x[i],h=x[j];
        if(l<=.001||h<=.001)continue;
        double eq=l*h/sqrt(l*l+h*h-l*h),r=l/h,root=sqrt(r*r-1),u=1/(r+root);
        double f=4*(1+u)/(1./3+u-u*u*(2*r+root)/3);
        double freq=2*1.38064852e-23*298/.003*1e10*sq(l+h)/(l*h);
        if(l<2000&&h<2000)freq+=turbulent*(l+h)*sq(l+h);
        double weight=exp(-eff*eq/f)*freq*w[i]*w[j]/p*(i==j?.5:1);
        double combined=cbrt(l*l*l+h*h*h),lp=1,hp=1,cp=1;
        for(int j2=0;j2<6;j2++,lp*=l,hp*=h,cp*=combined)
            if(j2!=3)dm[j2]+=weight*(cp-lp-hp);
    }
    // Couple precipitation to the three dissolved metal balances.
    for(int i=0;i<3;i++)dy[i+3]-=ymet[i]*dm[3]*1e-8*M_PI/6*3953/92.3555239;
    return 0;
}
