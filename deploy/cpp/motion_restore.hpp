#pragma once
#include "policy.hpp"

namespace as2w {
// Motion switching is asynchronous: BUSY and RPC timeout need a mode query.
// Inject time/wait to replay the hardware responses without opening DDS.
template<class Client,class Now,class Wait>
Json restore_mode(Client& client,const std::string& wanted,Now now,Wait wait) {
    Json result={{"restore_confirmed",false},{"restore_events",Json::array()}};
    const double started=now();
    double next_select=started;
    for(int poll=0;poll<60 && now()-started<15;++poll) {
        std::string form,name;
        const int check=client.CheckMode(form,name);
        result["restored_mode"]=name;
        result["restore_events"].push_back({{"seconds",now()-started},{"check_code",check},{"mode",name}});
        if(check==0 && name==wanted) { result["restore_confirmed"]=true; break; }
        if(now()>=next_select && now()-started<15) {
            const int code=client.SelectMode(wanted);
            result["restore_code"]=code;
            result["restore_events"].push_back({{"seconds",now()-started},{"select_code",code}});
            // 7002: SDK switcher busy; 3104: response timeout (may have applied).
            if(code!=0 && code!=7002 && code!=3104) {
                std::string final_form,final_name;
                const int final_check=client.CheckMode(final_form,final_name);
                result["restored_mode"]=final_name;
                result["restore_confirmed"]=final_check==0 && final_name==wanted;
                break;
            }
            next_select=now()+(code==7002 ? 1.0 : 3.0);
        }
        wait(0.25);
    }
    result["restore_seconds"]=now()-started;
    return result;
}
}
