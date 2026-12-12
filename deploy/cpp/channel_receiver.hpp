#pragma once
#include <unitree/robot/channel/channel_factory.hpp>

namespace as2w {
// Explicitly stop native callbacks before the SDK destroys its reader/listener.
// Callbacks only copy/check a sample; use queue=0 to avoid an extra SDK
// queue thread, including its empty-queue shutdown wait.
// Retain a handle while closing; assigning the SDK's mNative to null while a
// callback owns another reader reference can race in bundled CycloneDDS-CXX.
template<class Message> class StateSubscriber {
public:
    explicit StateSubscriber(std::string topic) : topic_(std::move(topic)) {}
    ~StateSubscriber() { try { CloseChannel(); } catch (...) {} }
    void InitChannel(std::function<void(const void*)> handler,int queue=0) {
        channel_=unitree::robot::ChannelFactory::Instance()->CreateRecvChannel<Message>(topic_,handler,queue);
    }
    void CloseChannel() {
        if (!channel_) return;
        auto reader=channel_->GetReader()->GetNative();
        reader.listener(nullptr,::dds::core::status::StatusMask::none());
        reader.close();
        channel_.reset();
    }
private:
    std::string topic_;
    unitree::robot::ChannelPtr<Message> channel_;
};
}
