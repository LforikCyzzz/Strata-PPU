#include "strata/prefill/moe_mmq.hpp"
#include "ggml.h"
#include <hggc_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
namespace mmq=strata::prefill::mmq;
void ck(hggcError_t e){if(e!=hggcSuccess){fprintf(stderr,"%s\n",hggcGetErrorString(e));exit(2);}}
struct Dev{void*p=nullptr;explicit Dev(size_t n){ck(hggcMalloc(&p,n));}~Dev(){hggcFree(p);}};
float scale(uint8_t x){if((x&127)==127)return 0;int e=(x>>3)&15,m=x&7;return std::ldexp(e?1.f+m/8.f:m/8.f,e?e-7:-6)*0.5f;}
int code(unsigned c){static const int a[]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};return a[c];}
uint8_t encode_e4(float x){unsigned best=0;float err=fabsf(x);for(unsigned c=1;c<=126;c++){float d=fabsf(x-2*scale(c));if(d<err||(d==err&&!(c&1))){best=c;err=d;}}return uint8_t(best);}
uint8_t encode_e2(float v,float e){float a=fabsf(v)*e;unsigned best=0;float err=a;for(unsigned c=1;c<8;c++){float d=fabsf(a-.5f*code(c));if(d<err){best=c;err=d;}}return uint8_t(best|((v<0)?8:0));}
uint8_t best_subscale(const float* x,float inv){float m=0;for(int j=0;j<16;j++)m=fmaxf(m,fabsf(x[j]*inv));int first=encode_e4(m/6.f),best=first;float err=INFINITY;for(int off:{0,-1,1,-2,2}){int c=first+off;if(c<0||c>126)continue;float d=scale(c),e=d>0?.5f/d:0.f,ss=0;for(int j=0;j<16;j++){float v=x[j]*inv;float z=fabsf(v)-fabsf(float(code(encode_e2(v,e))))*d;ss=std::fma(z,z,ss);}if(ss<err){err=ss;best=c;}}return uint8_t(best);}
int main(){constexpr int E=3,R=7,C=256,O=128;int32_t bounds[E+1]={0,2,2,7},src[R]={3,0,6,1,5,4,2},ids[R]={6,2,0,1,5,4,3};
 const size_t eb=mmq::matrix_bytes(GGML_TYPE_NVFP4,O,C);std::vector<uint8_t>w(E*eb+4096,0);for(size_t j=0;j<E*eb;j+=36){for(int k=0;k<4;k++)w[j+k]=0x30+(j+k)%16;for(int k=4;k<36;k++)w[j+k]=uint8_t(j*17+k*53);}
 std::vector<float>x(R*C);for(int r=0;r<R-1;r++)for(int k=0;k<C;k++)x[r*C+k]=std::sin(0.017f*(k+1)+0.3f*r)*(.1f+r*.08f);
 Dev dw(w.size()),dx(x.size()*4),ds(sizeof(src)),di(sizeof(ids)),db(sizeof(bounds)),dq(mmq::q8_bytes(R,C)),dys(R*4),dy(R*O*4);
 ck(hggcMemcpy(dw.p,w.data(),w.size(),hggcMemcpyHostToDevice));ck(hggcMemcpy(dx.p,x.data(),x.size()*4,hggcMemcpyHostToDevice));ck(hggcMemcpy(ds.p,src,sizeof src,hggcMemcpyHostToDevice));ck(hggcMemcpy(di.p,ids,sizeof ids,hggcMemcpyHostToDevice));ck(hggcMemcpy(db.p,bounds,sizeof bounds,hggcMemcpyHostToDevice));ck(hggcMemset(dy.p,255,R*O*4));ck(hggcDeviceSynchronize());
 bool fp4=mmq::fp4_activations(GGML_TYPE_NVFP4);const char* mode=getenv("STRATA_PREFILL_NVFP4");if(mode&&strcmp(mode,"w4a4")==0&&!fp4){fprintf(stderr,"software W4A4 silently disabled\n");return 3;}
 mmq::quantize((float*)dx.p,(int32_t*)ds.p,dq.p,GGML_TYPE_NVFP4,C,C,R,nullptr,(float*)dys.p);
 mmq::Product p{};p.w=dw.p;p.type=GGML_TYPE_NVFP4;p.w_rows=O;p.w_cols=C;p.expert_bytes=eb;p.n=E;p.xq=dq.p;p.bounds=(int32_t*)db.p;p.ids=(int32_t*)di.p;p.total_rows=R;p.max_rows=5;p.dst=(float*)dy.p;p.ld_dst=O;p.y_scale=fp4?(float*)dys.p:nullptr;
 mmq::Context ctx;ctx.run(p,nullptr);ck(hggcGetLastError());ck(hggcDeviceSynchronize());
 std::vector<float>got(R*O),ys(R),xf(R*C),wf(E*O*C);ck(hggcMemcpy(got.data(),dy.p,got.size()*4,hggcMemcpyDeviceToHost));
 if(fp4){int mismatch=0;std::vector<uint8_t>q(mmq::q8_bytes(R,C));ck(hggcMemcpy(q.data(),dq.p,q.size(),hggcMemcpyDeviceToHost));ck(hggcMemcpy(ys.data(),dys.p,R*4,hggcMemcpyDeviceToHost));for(int r=0;r<R;r++){const float* xx=x.data()+src[r]*C;float amax=0;for(int k=0;k<C;k++)amax=fmaxf(amax,fabsf(xx[k]));float expected=amax/(6.f*448.f),inv=expected>0?1.f/expected:0.f;if(fabsf(ys[r]-expected)>1e-6f*fmaxf(expected,1e-9f))mismatch++;const uint8_t*b=q.data()+r*144;for(int sub=0;sub<C/16;sub++){uint8_t es=best_subscale(xx+16*sub,inv);if(es!=b[sub])mismatch++;float sd=scale(es),ei=sd>0?.5f/sd:0.f;for(int j=0;j<16;j++){int k=sub*16+j;uint8_t v=b[16+sub*8+j%8],ac=j<8?v&15:v>>4;if(ac!=encode_e2(xx[k]*inv,ei))mismatch++;xf[r*C+k]=ys[r]*scale(b[sub])*code(ac);}}}printf("FP4 activation pack mismatches: %d\n",mismatch);if(mismatch)return 6;}
 else for(int r=0;r<R;r++)std::copy_n(x.data()+src[r]*C,C,xf.data()+r*C);
 auto* tr=ggml_get_type_traits(GGML_TYPE_NVFP4);for(int e=0;e<E;e++)tr->to_float(w.data()+e*eb,wf.data()+e*O*C,O*C);
 double err=0,ref=0,qe=0,qr=0;for(int r=0;r<R;r++)for(int k=0;k<C;k++){double a=x[src[r]*C+k],d=xf[r*C+k]-a;qe+=d*d;qr+=a*a;}
 for(int e=0;e<E;e++)for(int r=bounds[e];r<bounds[e+1];r++)for(int o=0;o<O;o++){double a=0;for(int k=0;k<C;k++)a+=double(wf[(e*O+o)*C+k])*xf[r*C+k];double g=got[ids[r]*O+o];if(!std::isfinite(g))return 4;err+=(g-a)*(g-a);ref+=a*a;if(src[r]==R-1&&g!=0)return 5;}
 double rel=sqrt(err/ref),qrel=sqrt(qe/qr);printf("%s routed product relative error %.7g activation error %.7g\n",fp4?"software W4A4":"W4A8",rel,qrel);return rel>(fp4?1e-4:0.04)||(fp4&&qrel>0.20);}
