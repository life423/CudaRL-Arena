// Included only by the offline snapshot target, inside the evaluator's namespace.
struct ShoreCapture {
    fs::path directory;
    std::string name;
    std::set<int> controls;
    ShoreCapture(const fs::path& output, const char* case_name):
        directory(output/"states"), name(case_name) {
        std::ifstream plan(output.string()+".capture.tsv");
        if(!plan) throw std::runtime_error("Missing capture schedule");
        std::string scheduled;
        int control;
        while(plan>>scheduled>>control) if(scheduled==name) controls.insert(control);
        fs::create_directories(directory);
    }
    void save(const chooser::World& world,const std::string& suffix) const {
        cudarl::checkpoint::Writer bytes;
        bytes.value<uint32_t>(1);
        bytes.value(world);
        cudarl::checkpoint::write_atomic((directory/(name+"-"+suffix+".bin")).u8string(),bytes.data);
    }
    void decision(const chooser::World& world,int control,int action) const {
        if(controls.count(control))
            save(world,"c"+std::to_string(control)+"-a"+std::to_string(action));
    }
    void stall_crossed(int control,int consecutive) const {
        if(consecutive==408 && !controls.empty()) {
            std::ofstream out(directory/(name+"-stall-crossings.csv"),std::ios::app);
            out.exceptions(std::ios::badbit|std::ios::failbit);
            out<<control<<','<<consecutive<<'\n';
        }
    }
};
