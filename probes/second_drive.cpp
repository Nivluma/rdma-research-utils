// Physical concurrency diagnostic. Only synthetic bytes go to the second drive.
#include "expert_bank.hpp"
#include <future>
#include <iostream>
#include <random>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using namespace ds1214;
namespace {
constexpr size_t n=Admission::payload;
constexpr size_t slices=12;
constexpr size_t visits=72;
constexpr uint64_t reserve=32ULL<<30;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){
    return std::chrono::duration<double>(Clock::now()-t).count();
}
struct Scratch {
    int fd=-1;
    const fs::path root=fs::path(getenv("NIVLUMA_PROBE_VOL")?getenv("NIVLUMA_PROBE_VOL"):"/Volumes/External");
    std::array<string,slices> sums;
    Scratch()=default;
    Scratch(const Scratch&)=delete;
    ~Scratch(){if(fd>=0)::close(fd);}
    void prepare(const fs::path &model){
        struct stat vol{}, parent{}, source{}, internal{};
        require(!::lstat(root.c_str(),&vol) && S_ISDIR(vol.st_mode) &&
                !::stat("/Volumes",&parent) && !::stat(model.c_str(),&source) &&
                !::stat(".",&internal) && vol.st_dev!=parent.st_dev &&
                vol.st_dev!=source.st_dev && vol.st_dev!=internal.st_dev,"no independent mount");
        auto space=fs::space(root);
        require(space.available>reserve+n*slices && space.capacity>400000000000ULL &&
                space.capacity<550000000000ULL,"volume or free-space check");
        std::cout<<"second_capacity="<<space.capacity<<" free="<<space.available<<std::endl;
        string tmpl=(root/"probe-XXXXXX").string();
        char path[256];
        require(tmpl.size()<sizeof(path),"volume path too long");
        memcpy(path,tmpl.c_str(),tmpl.size()+1);
        require(::mkdtemp(path)!=nullptr,"cannot create private research directory");
        int dir=::open(path,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
        require(dir>=0,"cannot open research directory");
        struct stat d{};
        require(!::fstat(dir,&d) && d.st_dev==vol.st_dev && d.st_uid==getuid() &&
                (d.st_mode&0077)==0,"unexpected directory");
        fd=::openat(dir,"probe",O_RDWR|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
        require(fd>=0 && ::unlinkat(dir,"probe",0)==0,"private temporary descriptor");
        struct stat current{};
        require(!::lstat(path,&current) && S_ISDIR(current.st_mode) &&
                current.st_dev==d.st_dev && current.st_ino==d.st_ino &&
                !::rmdir(path),"private directory cleanup");
        ::close(dir);
        require(set_streaming(fd),"F_NOCACHE unavailable");
        std::mt19937_64 rng(1214);
        Bytes data(n);
        for(size_t i=0;i<slices;i++){
            require(fs::space(root).available>reserve+n,"free-space reserve");
            for(size_t j=0;j<n;j+=8){
                auto x=rng();
                std::memcpy(data.data()+j,&x,8);
            }
            sums[i]=sha_bytes(data.data(),n);
            transfer_probe(i,data,true);
        }
        require(!::fsync(fd),"flush synthetic file");
    }
    void transfer_probe(size_t slot,Bytes &buf,bool write){
        for(size_t done=0;done<n;){
            size_t off=slot*n+done;
            auto k=write ? ::pwrite(fd,buf.data()+done,n-done,off)
                         : ::pread(fd,buf.data()+done,n-done,off);
            if(k<0 && errno==EINTR)continue;
            require(k>0,"probe transfer");
            done+=size_t(k);
        }
    }
};
struct Request {
    SafetensorsFile::ResolvedSlice part;
    size_t offset,length;
};
using Jobs=vector<Request>;
Jobs plan(Checkpoint &c,int l,int i){
    Jobs jobs;
    auto root="layers."+std::to_string(l)+".ffn.experts."+std::to_string(i)+".";
    size_t total=0;
    for(auto w:{"w1","w3","w2"}) for(auto ext:{".weight",".scale"}){
        auto k=root+w+ext;
        auto from=c.file.resolve(k);
        require(from.fd!=from.fd_nocache,"uncached checkpoint missing");
        size_t rows=c.file.info(k).shape[0];
        size_t stride=c.file.info(k).nbytes/rows;
        for(size_t j=0;j<rows;j+=4096){
            size_t count=std::min<size_t>(4096,rows-j)*stride;
            jobs.push_back({from,j*stride,count});
            total+=count;
        }
    }
    require(jobs.size()==8 && total==n,"invalid request geometry");
    return jobs;
}
}
int main(int argc,char **argv){
    try{
        require(argc==4,"model metadata routes");
        Checkpoint c(argv[1],argv[2]);
        std::ifstream file(argv[3]);
        vector<Jobs> jobs;
        for(int i=0;i<12;i++){
            int l=-1;
            require(bool(file>>l) && l>=0 && l<40,"layer");
            for(int j=0;j<6;j++){
                int id=-1;
                require(bool(file>>id) && id>=0 && id<384,"expert id");
                jobs.push_back(plan(c,l,id));
            }
        }
        string tail;
        require(!(file>>tail),"extra route data");
        Scratch disk;
        disk.prepare(argv[1]);
        Bytes a(n),b(n);
        std::array<string,visits> sums;
        auto primary=[&](size_t i){
            size_t pos=0;
            for(auto &job:jobs[i]){
                SafetensorsFile::pread_resolved(job.part,job.offset,a.data()+pos,job.length,true);
                pos+=job.length;
            }
        };
        auto second=[&](size_t i){disk.transfer_probe((i*7)%slices,b,false);};
        for(int mode:{0,1,2,2,1,0}){
            double sec=0;
            bool both=mode==2;
            for(size_t i=0;i<visits;i++){
                auto start=Clock::now();
                std::future<void> worker;
                if(both)worker=std::async(std::launch::async,second,i);
                if(mode!=1)primary(i);
                if(mode==1)second(i);
                if(both)worker.get();
                sec+=elapsed(start);
                if(mode!=1){
                    auto hash=sha_bytes(a.data(),a.size());
                    if(sums[i].empty())sums[i]=hash;
                    require(hash==sums[i],"checkpoint probe mismatch");
                }
                if(mode!=0)require(sha_bytes(b.data(),b.size())==disk.sums[(i*7)%slices],"synthetic digest mismatch");
            }
            std::cout<<"mode="<<mode<<" bytes="<<n*visits*(1+both)<<" time_s="<<sec
                     <<" MBps="<<double(n*visits*(1+both))/1e6/sec<<std::endl;
        }
        std::cout<<"PASS independent descriptors, two sweeps, SHA-256 checked after each read"<<std::endl;
    }catch(const std::exception &e){
        std::cerr<<"failed: "<<e.what()<<std::endl;
        return 1;
    }
}
