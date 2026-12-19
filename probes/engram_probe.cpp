// Bounded, read-only access comparison for actual Engram row demands.
// No weight conversion, model state writes, or generation here.
#include "checkpoint.hpp"
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <future>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
using namespace ds1214;
using Slice=SafetensorsFile::ResolvedSlice;
using Row=std::array<uint8_t,264>;
using Key=std::pair<int,int>;
using Clock=std::chrono::steady_clock;
struct Table {
    Slice weight,scale;
    const uint8_t *w,*s;
    Table(Checkpoint &c,int layer){
        auto p="layers."+std::to_string(layer)+".engram.embed.";
        auto init=[&](string name,Slice &part,const uint8_t *&base,size_t stride){
            part=c.file.resolve(name);
            base=c.file.tensor_ptr(name);
            require(base && part.nbytes==size_t(c.file.info(name).shape.at(0))*stride &&
                    part.fd_nocache!=part.fd,"table geometry or descriptor");
            // This diagnostic process alone. Avoid unnecessary sequential read-ahead.
            auto size=sysconf(_SC_PAGESIZE);
            require(size>=4096,"invalid page size");
            auto pg=uintptr_t(size);
            auto rounded=uintptr_t(base)/pg*pg;
            require(!madvise(reinterpret_cast<void*>(rounded),part.nbytes+(uintptr_t(base)-rounded),MADV_RANDOM),
                    "sparse mapping advice failed");
        };
        init(p+"weight",weight,w,256);
        init(p+"scale",scale,s,8);
        require(weight.nbytes/256==scale.nbytes/8,"table row count");
    }
    void fetch(size_t i,Row &row,bool mapped)const{
        require(i<scale.nbytes/8,"row outside Engram");
        if(mapped){
            std::memcpy(row.data(),w+i*256,256);
            std::memcpy(row.data()+256,s+i*8,8);
        }else{
            SafetensorsFile::pread_resolved(weight,256*i,row.data(),256,true);
            SafetensorsFile::pread_resolved(scale,8*i,row.data()+256,8,true);
        }
    }
};
int main(int argc,char **argv){
    try{
        require(argc==4,"metadata paths and input ids required");
        Checkpoint ck(argv[1],argv[2]);
        std::ifstream stream(argv[3]);
        vector<int32_t> ids;
        for(int token;stream>>token;){
            require(token>=0 && token<129280 && token!=129264 && token!=1 && ids.size()<128,"invalid token");
            ids.push_back(token);
        }
        require(stream.eof() && ids.size()==110 && ids[0]==0,"expected full captured stream");
        require(ck.config.ple_n_heads==24,"Engram geometry");
        const Table tables[]={Table(ck,1),Table(ck,14)};
        vector<Key> jobs;
        std::map<Key,int> first;
        vector<int> origin;
        for(int pos=0;pos<int(ids.size());pos++)for(int t=0;t<2;t++){
            int32_t rows[24]{};
            ck.config.engram_hash_token(t,ids,pos,rows);
            for(auto r:rows){
                require(r>=0 && size_t(r)<tables[t].weight.nbytes/256,"bad row");
                Key k{t,r};
                origin.push_back(first.emplace(k,int(jobs.size())).first->second);
                jobs.push_back(k);
            }
        }
        using Page=std::pair<size_t,off_t>;
        for(size_t page:{4096u,16384u}){
            std::set<Page> blocks;
            for(auto [t,r]:jobs){
                auto add=[&](Slice s,size_t size){
                    auto start=s.file_offset+size*r;
                    for(auto i=start/page;i<=(start+size-1)/page;i++)blocks.emplace(s.shard_idx,i);
                };
                add(tables[t].weight,256);add(tables[t].scale,8);
            }
            std::cout<<"page_model "<<page<<" distinct="<<blocks.size()<<" bytes="<<blocks.size()*page<<std::endl;
        }
        vector<Row> result(jobs.size()),gold;
        for(int mode:{0,1,2,3,3,2,1,0}){
            std::fill(result.begin(),result.end(),Row{});
            auto start=Clock::now();
            auto lane=[&](size_t begin,size_t end){
                for(size_t i=begin;i<end;i++){
                    auto [t,r]=jobs[i];
                    if(mode==2 && size_t(origin[i])!=i)result[i]=result[origin[i]];
                    else tables[t].fetch(r,result[i],mode==3);
                }
            };
            if(mode==1){
                // Only the current token's two lookup tables are known at release.
                for(size_t i=0;i<jobs.size();i+=48){
                    auto worker=std::async(std::launch::async,lane,i+24,i+48);
                    lane(i,i+24);
                    worker.get();
                }
            }else lane(0,jobs.size());
            double sec=std::chrono::duration<double>(Clock::now()-start).count();
            if(gold.empty())gold=result;
            require(result==gold,"Engram row mismatch");
            std::cout<<"mode="<<mode<<" rows="<<jobs.size()<<" unique="<<first.size()
                     <<" seconds="<<sec<<" ms_per_token="<<1000*sec/ids.size()
                     <<" sha="<<sha_bytes(result.data(),result.size()*sizeof(Row))<<std::endl;
        }
        std::cout<<"PASS native row equality on all eight trials"<<std::endl;
    }catch(const std::exception&e){std::cerr<<"failed: "<<e.what()<<std::endl;return 1;}
}
