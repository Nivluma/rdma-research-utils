#include "checkpoint.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <numeric>
using namespace ds1214;
using Slice=SafetensorsFile::ResolvedSlice;
struct Piece { Slice slice; size_t offset,n; };
struct Group {
    vector<Piece> jobs;
    vector<string> hashes;
    void add(Checkpoint &c,int layer,int expert){
        require(layer>=0 && layer<40 && expert>=0 && expert<384,"bad trace");
        auto p="layers."+std::to_string(layer)+".ffn.experts."+std::to_string(expert)+".";
        for(auto m:{"w1","w3","w2"}){
            for(auto ext:{".weight",".scale"}){
                auto key=p+m+ext;
                auto slice=c.file.resolve(key);
                size_t rows=c.file.info(key).shape[0];
                require((rows==2304 || rows==5120) && slice.nbytes%rows==0,"expert shape");
                size_t stride=slice.nbytes/rows;
                for(size_t i=0;i<rows;i+=4096)
                    jobs.push_back({slice,i*stride,std::min<size_t>(4096,rows-i)*stride});
            }
        }
    }
    double time_reads(bool sorted,unsigned depth){
        vector<size_t> order(jobs.size());
        std::iota(order.begin(),order.end(),0);
        if(sorted) std::sort(order.begin(),order.end(),[&](size_t a,size_t b){
            auto key=[&](size_t k){auto &j=jobs[k];return std::make_pair(j.slice.shard_idx,j.slice.file_offset+j.offset);};
            return key(a)<key(b);
        });
        vector<Bytes> results;
        size_t total=0;
        for(auto &j:jobs){
            total+=j.n;
            require(j.slice.fd_nocache!=j.slice.fd,"uncached descriptor unavailable");
            results.emplace_back(j.n);
        }
        require(total==6*18800640 && jobs.size()==48,"geometry");
        std::atomic<size_t> next{0};
        auto worker=[&]{
            for(size_t i;(i=next.fetch_add(1))<order.size();){
                size_t ix=order[i];
                auto &j=jobs[ix];
                SafetensorsFile::pread_resolved(j.slice,j.offset,results[ix].data(),j.n,true);
            }
        };
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        vector<std::future<void>> active;
        for(unsigned i=1;i<depth;i++)active.emplace_back(std::async(std::launch::async,worker));
        worker();
        for(auto &f:active) f.get();
        double seconds=std::chrono::duration<double>(Clock::now()-start).count();
        vector<string> sums;
        for(auto &b:results) sums.push_back(sha_bytes(b.data(),b.size()));
        if(hashes.empty())hashes=std::move(sums);
        else require(hashes==sums,"changed response bytes");
        return seconds;
    }
};
int main(int argc,char **argv){
    try{
        require(argc==4,"expected checkpoint, metadata and trace");
        Checkpoint reader(argv[1],argv[2]);
        std::ifstream input(argv[3]);
        vector<Group> groups(12);
        for(auto &g:groups){
            int layer,expert;
            require(bool(input>>layer),"short trace");
            for(int j=0;j<6;j++){
                require(bool(input>>expert),"short row");
                g.add(reader,layer,expert);
            }
        }
        string extra;
        require(!(input>>extra),"long trace");
        // Reverse the second sweep to expose warming and order effects.
        for(int sweep=0;sweep<2;sweep++){
            for(int i=0;i<6;i++){
                int k=sweep?5-i:i,depth=1<<(k%3);
                double seconds=0;
                vector<double> times;
                for(auto &g:groups){double t=g.time_reads(k>=3,depth);times.push_back(t);seconds+=t;}
                std::sort(times.begin(),times.end());
                std::cout<<"sweep="<<sweep<<" sorted="<<(k>=3)<<" threads="<<depth<<" bytes="<<groups.size()*6*18800640
                         <<" elapsed="<<seconds<<" MBps="<<double(groups.size()*6*18800640)/1e6/seconds
                         <<" median_ms="<<500*(times[5]+times[6])<<" max_ms="<<1000*times.back()<<std::endl;
            }
        }
        std::cout<<"PASS 12 groups, 576 slices per sweep setting, all SHA-256 equal\n";
    }catch(const std::exception &e){std::cerr<<"failed: "<<e.what()<<'\n';return 1;}
}
