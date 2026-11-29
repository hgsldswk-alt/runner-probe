// 单声道格式逐个模块接入探测：./probe <模块名> ，接成 player → 模块 → mainMixer，打印 OK；不支持会直接抛 ObjC 异常退出。
import AVFoundation
import AudioToolbox
let which = CommandLine.arguments[1]
let ch = AVAudioChannelCount(Int(CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : "1") ?? 1)
let format = AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: ch)!
let engine = AVAudioEngine(), player = AVAudioPlayerNode()
var node: AVAudioNode
switch which {
case "pitch": node = AVAudioUnitTimePitch()
case "distortion": node = AVAudioUnitDistortion()
case "reverb": node = AVAudioUnitReverb()
case "delay": node = AVAudioUnitDelay()
case "eq": node = AVAudioUnitEQ(numberOfBands: 2)
default:
    var d = AudioComponentDescription(componentType: kAudioUnitType_Effect, componentSubType: kAudioUnitSubType_PeakLimiter,
                                      componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0)
    node = AVAudioUnitEffect(audioComponentDescription: d)
}
engine.attach(player); engine.attach(node)
engine.connect(player, to: node, format: format)
engine.connect(node, to: engine.mainMixerNode, format: format)
print("PROBE OK", which, ch, "声道")
