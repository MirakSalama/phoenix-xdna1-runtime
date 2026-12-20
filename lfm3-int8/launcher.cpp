// Keep the engine lifetime tied to Bionic even on abrupt model unload.
#include <windows.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
namespace fs = std::filesystem;
int wmain(int argc, wchar_t** argv) {
    wchar_t buf[32768];
    DWORD n=GetModuleFileNameW(nullptr,buf,32768);
    if (!n || n>=32768) return 1;
    fs::path dir=fs::path(buf).parent_path();
    std::wstring model;
    bool native=true;
    for(int i=1;i<argc;i++){
        std::wstring s(argv[i]);
        if((s==L"-m" || s==L"--model") && i+1<argc) model=argv[++i];
        if((s==L"-c" || s==L"--ctx-size") && i+1<argc){
            auto ctx=wcstol(argv[++i],nullptr,10);
            if(ctx<1 || ctx>1024) native=false;
        }
        if(s==L"--phoenix-plan" || s==L"--embedding" || s==L"--embeddings" ||
           s==L"--mmproj" || s==L"--lora" || s==L"--ssl-key-file") native=false;
    }
    native = native && fs::path(model).filename()==L"LFM3-1.7B-QAD-Q4_0.gguf";
    auto exe=dir/L"phoenix-auto.exe";
    std::wstring extra;
    if(native){
        std::string root;
        std::ifstream config(dir/L"portable.txt");
        if(!getline(config,root)) return 2;
        exe=fs::u8path(root)/L"runtime/python/python.exe";
        extra=L" -I -B -u \""+(dir/L"bridge.py").wstring()+L"\"";
    }
    std::wstring cmd=L"\""+exe.wstring()+L"\""+extra;
    for(int i=1;i<argc;i++){
        cmd+=L" \"";
        size_t slashes=0;
        for(auto p=argv[i];*p;p++){
            if(*p==L'\\'){++slashes;continue;}
            cmd.append(*p==L'"'?2*slashes+1:slashes,L'\\');
            slashes=0;cmd+=*p;
        }
        cmd.append(2*slashes,L'\\');cmd+=L'"';
    }
    HANDLE job=CreateJobObjectW(nullptr,nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if(!job || !SetInformationJobObject(job,JobObjectExtendedLimitInformation,&info,sizeof(info))) return 3;
    STARTUPINFOW si{};si.cb=sizeof(si);
    PROCESS_INFORMATION pi{};
    if(!CreateProcessW(exe.c_str(),cmd.data(),nullptr,nullptr,TRUE,CREATE_SUSPENDED,nullptr,nullptr,&si,&pi)) return 4;
    if(!AssignProcessToJobObject(job,pi.hProcess) || ResumeThread(pi.hThread)==DWORD(-1)){
        TerminateProcess(pi.hProcess,5);return 5;
    }
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess,INFINITE);
    DWORD code=1;
    GetExitCodeProcess(pi.hProcess,&code);
    CloseHandle(pi.hProcess); CloseHandle(job);
    return code;
}
