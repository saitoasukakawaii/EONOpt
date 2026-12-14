#include "eonopt/core.hpp"
#include <fstream>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace eonopt;
namespace {
ParameterSpace load(const char* file){
    std::ifstream in(file);if(!in)throw std::runtime_error("cannot read parameter space");
    std::vector<Parameter> params;std::string line;
    while(std::getline(in,line)){
        if(line.empty()||line[0]=='#')continue;
        std::istringstream is(line);Parameter p;std::string scale,extra;
        if(!(is>>p.name>>p.lower>>p.upper>>scale)||(is>>extra))throw std::invalid_argument("expected name lower upper linear|log");
        if(scale=="log")p.scale=Scale::logarithmic;else if(scale!="linear")throw std::invalid_argument("unknown scale");
        params.push_back(p);
    }return ParameterSpace(params);
}
std::uint64_t integer(const std::string& s){if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("expected unsigned integer");return std::stoull(s);}
void vector_json(const Vector& x){std::cout<<'[';for(std::size_t i=0;i<x.size();++i){if(i)std::cout<<',';std::cout<<x[i];}std::cout<<']';}
std::size_t morris_count(const ParameterSpace& s,std::size_t n){
    if(n<2||n>1000000/(s.size()+1))throw std::invalid_argument("Morris design row limit");
    return n*(s.size()+1);
}
Vector response_file(const char* path,std::size_t count){
    std::ifstream in(path);if(!in)throw std::runtime_error("cannot read responses");
    Vector y;double v;
    while(in>>v){if(y.size()==count||!std::isfinite(v))throw std::invalid_argument("too many/nonfinite responses");y.push_back(v);}
    if(!in.eof()||y.size()!=count)throw std::invalid_argument("invalid response text or row count");
    return y;
}
}
int main(int argc,char** argv){
    try{
        if(argc<5||argc>7)throw std::invalid_argument("usage: eonopt_cli lhs|sobol-design SPACE N SEED; sobol-index SPACE N SEED VALUES; morris-design SPACE TRAJECTORIES SEED LEVELS; morris-index SPACE TRAJECTORIES SEED LEVELS VALUES");
        const std::string mode=argv[1];auto s=load(argv[2]);auto count=integer(argv[3]),seed=integer(argv[4]);
        if(count>std::numeric_limits<std::size_t>::max())throw std::length_error("count too large");
        const auto n=static_cast<std::size_t>(count);std::cout<<std::setprecision(17);
        if(mode=="lhs"&&argc==5){auto design=latin_hypercube(s,n,seed);std::cout<<'[';for(std::size_t i=0;i<design.size();++i){if(i)std::cout<<',';vector_json(s.denormalize(design[i]));}std::cout<<"]\n";}
        else if(mode=="sobol-design"&&argc==5){SobolDesign d(s,n,seed);std::cout<<'[';for(std::size_t i=0;i<d.size();++i){if(i)std::cout<<',';vector_json(s.denormalize(d.point(i)));}std::cout<<"]\n";}
        else if(mode=="sobol-index"&&argc==6){SobolDesign d(s,n,seed);std::ifstream in(argv[5]);if(!in)throw std::runtime_error("cannot read responses");Vector y;double value;while(in>>value){if(y.size()==d.size())throw std::invalid_argument("too many responses");y.push_back(value);}if(!in.eof())throw std::invalid_argument("invalid response text");auto r=sobol_jansen(d,y);std::cout<<"{\"first\":";vector_json(r.first);std::cout<<",\"total\":";vector_json(r.total);std::cout<<",\"variance\":"<<r.variance<<"}\n";}
        else if((mode=="morris-design"&&argc==6)||(mode=="morris-index"&&argc==7)){
            const auto levels=integer(argv[5]);
            if(levels<4||levels>64||levels%2)throw std::invalid_argument("Morris levels must be even, 4..64");
            const auto expected=morris_count(s,n);
            if(mode=="morris-design"){
                Matrix points;points.reserve(expected);
                Evaluator e(s,[&](const Vector& physical){points.push_back(physical);return Vector{0.};},expected);
                const auto result=morris(e,n,static_cast<unsigned>(levels),seed);
                if(result.evaluations!=expected||points.size()!=expected)throw std::runtime_error("Morris row accounting");
                std::cout<<'[';for(std::size_t i=0;i<points.size();++i){if(i)std::cout<<',';vector_json(points[i]);}std::cout<<"]\n";
            }else{
                const auto y=response_file(argv[6],expected);std::size_t cursor=0;
                Evaluator e(s,[&](const Vector&){return Vector{y.at(cursor++)};},expected);
                const auto r=morris(e,n,static_cast<unsigned>(levels),seed);
                if(cursor!=expected||r.evaluations!=expected)throw std::runtime_error("Morris row accounting");
                std::cout<<"{\"mean\":";vector_json(r.mean);std::cout<<",\"mean_absolute\":";vector_json(r.mean_absolute);
                std::cout<<",\"standard_deviation\":";vector_json(r.standard_deviation);std::cout<<"}\n";
            }
        }
        else throw std::invalid_argument("invalid mode or arguments");
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
