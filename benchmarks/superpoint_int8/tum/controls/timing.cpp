// C++17. Read the fixture produced by pack_timing.py on a little-endian host.
// The measured interval covers one call to refine3, including the loss checks.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
extern "C" int refine3(const float*,int,int,const double*,double*);
namespace {
using Pose=std::array<double,6>;
using Clock=std::chrono::steady_clock;
const double K[4]={525.,525.,319.5,239.5};
constexpr int Runs=7;
struct Record {
    uint32_t n=0,mode=0,turn=0,steps=0;
    Pose start{},target{};
    std::vector<float> points;
    std::array<double,Runs> us{};
};

void read(std::ifstream& f,void *dest,size_t n) {
    if (!f.read(static_cast<char*>(dest),static_cast<std::streamsize>(n)))
        throw std::runtime_error("Truncated input");
}
std::vector<Record> load(const char *path) {
    std::ifstream f(path,std::ios::binary);
    if(!f)throw std::runtime_error("Cannot open input");
    char magic[8];read(f,magic,8);
    if(std::memcmp(magic,"PNPTEST1",8))throw std::runtime_error("Input header");
    std::vector<Record> rows;
    while(f.peek()!=EOF) {
        Record r;
        read(f,&r.n,4); read(f,&r.mode,4); read(f,&r.turn,4); read(f,&r.steps,4);
        if(r.n<6||r.n>512||r.mode>1||r.turn>1||r.steps>3)throw std::runtime_error("Input field");
        read(f,r.start.data(),48);read(f,r.target.data(),48);
        r.points.resize(5*r.n);read(f,r.points.data(),r.points.size()*4);
        if(rows.size()>=2760)throw std::runtime_error("Too many rows");
        rows.emplace_back(std::move(r));
    }
    if(rows.size()!=2760)throw std::runtime_error("Need the full benchmark");
    return rows;
}
double quant(const std::vector<double>& y,double p) {
    double x=p*(y.size()-1);
    size_t l=static_cast<size_t>(x);
    return y[l]+(x-l)*(y[std::min(l+1,y.size()-1)]-y[l]);
}
}
int main(int argc,char**argv) try {
    static_assert(sizeof(float)==4 && sizeof(double)==8);
    if(argc!=2){std::cerr<<"usage: timing inputs.bin\n";return 2;}
    auto records=load(argv[1]);
    double maxT=0,maxR=0;
    int mismatch=0;
    for (int pass=-1;pass<Runs;++pass) {
        for(size_t i=0;i<records.size();++i) {
            auto& r=records[(pass%2==0)?i:records.size()-1-i];
            auto pose=r.start;
            const auto t0=Clock::now();
            const int ok=refine3(r.points.data(),static_cast<int>(r.n),5,K,pose.data());
            const auto t1=Clock::now();
            if(pass>=0) r.us[pass]=std::chrono::duration<double,std::micro>(t1-t0).count();
            if (ok!=static_cast<int>(r.steps))++mismatch;
            double t2=0,r2=0;
            for(int j=0;j<6;++j) {
                const double d=pose[j]-r.target[j];
                if(!std::isfinite(d))throw std::runtime_error("Nonfinite output");
                (j<3?r2:t2)+=d*d;
            }
            maxT=std::max(maxT,std::sqrt(t2));
            maxR=std::max(maxR,std::sqrt(r2));
        }
    }
    std::cout<<std::setprecision(12)<<"{\"rows\":"<<records.size()<<",\"runs\":"<<Runs
             <<",\"step_mismatches\":"<<mismatch<<",\"max_translation_m\":"<<maxT
             <<",\"max_rvec_norm_rad\":"<<maxR;
    for(auto& r:records)std::sort(r.us.begin(),r.us.end());
    for(int m=0;m<2;m++)for(int t=0;t<2;t++) {
        std::vector<double> samples;
        for(auto& r:records) if(static_cast<int>(r.mode)==m && (!t||r.turn))
            samples.push_back(r.us[Runs/2]);
        std::sort(samples.begin(),samples.end());
        if(samples.size()!=(t?86:1380))throw std::runtime_error("Bad group size");
        std::cout<<",\""<<(m?"int8":"fp16")<<(t?"_turn":"_all")<<"\":{\"n\":"<<samples.size()
                 <<",\"p50_us\":"<<quant(samples,.5)<<",\"p95_us\":"<<quant(samples,.95)<<"}";
    }
    std::cout<<"}\n";
    return mismatch||maxT>1e-8||maxR>1e-8?1:0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 2;}
