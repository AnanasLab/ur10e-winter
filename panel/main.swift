import AppKit
import Foundation
import Darwin

let mappings:[UInt16:String] = [0:"a",1:"s",2:"d",3:"f",7:"x",8:"c",9:"v",12:"q",13:"w",14:"e",15:"r",49:"space",51:"reset",123:"left",124:"right",125:"down",126:"up"]
let audit=CommandLine.arguments.contains("--verify-panel")
let app = NSApplication.shared
struct Report:Decodable { let status:String; let outcome:String?; let score:Int; let score_time_s:Double?; let alignment_fraction:Double? }
struct Sample:Decodable {
    let mode,state,why:String
    let view,seed,tick,maximum,limit_s:Int
    let width,time_s:Double
    let blocked:Bool
    let result:Report?
}
func clockText(_ seconds:Int)->String {
    return String(format:"%d:%02d",seconds/60,seconds%60)
}
final class PipeLink {
    let task=Process(), reader=Pipe(), writer=Pipe()
    var receiving:((Sample,Data)->Void)?
    var finished:(()->Void)?
    func start() {
        task.executableURL=URL(fileURLWithPath:"/usr/bin/ssh")
        // The same stand is available over the lab LAN or the Gifts relay.
        var args = ["-T", "-o", "ConnectTimeout=75", "-o", "BatchMode=yes",
                    "-o", "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=20",
                    "-o", "ServerAliveCountMax=9"]
        args += [ProcessInfo.processInfo.environment["UR10E_SSH_HOST"] ?? "robot-lab"]
        task.arguments = args + ["cd /home/robot/sorbonne-sim/winter-20261216 && exec ./run -m sorbonne_control.manual"]
        task.standardInput=writer;task.standardOutput=reader
        task.terminationHandler={ [weak self] _ in DispatchQueue.main.async{ self?.finished?() } }
        do {try task.run()} catch {finished?();return}
        let input=reader.fileHandleForReading
        DispatchQueue.global(qos:.userInitiated).async { [weak self] in
            func exact(_ n:Int)->Data? {
                if n==0 {return Data()}
                var ret=Data()
                while ret.count<n {
                    let chunk=input.readData(ofLength:n-ret.count)
                    if chunk.isEmpty {return nil}
                    ret.append(chunk)
                }
                return ret
            }
            while let head=exact(8) {
                let j=head.prefix(4).reduce(0){$0*256+Int($1)}
                let k=head.suffix(4).reduce(0){$0*256+Int($1)}
                guard (1...32768).contains(j),k<8000000,let data=exact(j),let jpg=exact(k),
                    let s=try? JSONDecoder().decode(Sample.self,from:data) else {break}
                DispatchQueue.main.async{ self?.receiving?(s,jpg) }
            }
        }
    }
    func send(_ v:[Any]) {
        guard task.isRunning,var buf=try? JSONSerialization.data(withJSONObject:v) else {return}
        buf.append(10)
        try? writer.fileHandleForWriting.write(contentsOf:buf)
    }
    func close() {
        send(["exit"])
        try? writer.fileHandleForWriting.close()
        
    }
}
func label(_ title:String,_ size:CGFloat=14,_ weight:NSFont.Weight = .regular)->NSTextField {
    let v=NSTextField(labelWithString:title)
    v.font=NSFont.systemFont(ofSize:size, weight:weight)
    v.lineBreakMode = .byTruncatingTail
    return v
}
final class Desk:NSObject, NSApplicationDelegate, NSWindowDelegate {
    let win=NSWindow(contentRect:NSRect(x:0,y:0,width:1080,height:772),styleMask:[.titled,.closable,.miniaturizable],backing:.buffered,defer:false)
    let mode=NSSegmentedControl(labels:["Шары","Снеговики","Подарки","Кольцо","Под ёлку"],trackingMode:.selectOne,target:nil,action:nil)
    let views=NSSegmentedControl(labels:["Запястье","Плечо","Слева","Справа"],trackingMode:.selectOne,target:nil,action:nil)
    let seed=NSTextField(string:"0")
    let demo=NSButton(checkboxWithTitle:"Старое демо · 6",target:nil,action:nil)
    let next=NSButton(title:"Загрузить",target:nil,action:nil)
    let play=NSButton(title:"Начать",target:nil,action:nil)
    let finish=NSButton(title:"Завершить попытку",target:nil,action:nil)
    let photo=NSImageView()
    let info=label("Выберите среду и номер раскладки.",15,.medium)
    let status=label("Симуляция",14,.semibold)
    let link=PipeLink()
    var held=Set<String>()
    var phase="init", started=false, stopping=false
    var last=0.0
    var checkpoint=0
    func applicationDidFinishLaunching(_ note:Notification){
        win.delegate=self
        win.title="Sorbonne Winter   ·   UR10e   /   Isaac Sim"
        win.center()
        func put(_ v:NSView,_ x:CGFloat,_ top:CGFloat,_ w:CGFloat,_ h:CGFloat) {
            v.frame=NSRect(x:x,y:772-top-h,width:w,height:h)
            win.contentView!.addSubview(v)
        }
        put(mode,13,12,388,32);mode.selectedSegment=CommandLine.arguments.contains("--snowmen") ? 1 : 0
        put(label("Seed"),410,20,39,22);put(seed,452,16,84,25)

        put(next,548,12,126,32)
        put(views,698,12,364,32);views.selectedSegment=1
        put(photo,18,55,1044,586)
        photo.imageScaling = .scaleProportionallyUpOrDown
        photo.wantsLayer=true;photo.layer?.backgroundColor=NSColor(calibratedWhite:0.095,alpha:1).cgColor
        put(status,19,655,188,26)
        put(info,205,655,523,26)
        put(play,731,649,119,35); put(finish,855,649,210,35)
        put(label("W S  ·  A D  ·  R F     движение          Стрелки     наклон          Q E     поворот          X C     открыть / закрыть",14),20,701,1034,25)
        put(label("Shift     точный ход          Пробел     торможение          1–4     камеры          Таймер показывает время симуляции",14),20,732,1034,22)
        next.target=self;next.action=#selector(loadLayout)
        views.target=self;views.action=#selector(camera)
        play.target=self;play.action=#selector(begin)
        finish.target=self;finish.action=#selector(done)
        ui()
        link.receiving={ [weak self] s,img in self?.receive(s,img) }
        link.finished={ [weak self] in
            self?.phase="lost";self?.info.stringValue="Соединение закрыто. Откройте панель заново."
            self?.ui()
        }
        NSEvent.addLocalMonitorForEvents(matching:[.keyDown,.keyUp,.flagsChanged]){ [weak self] e in
            guard let self=self,self.win.isKeyWindow,self.phase=="play" else{return e}
            if e.modifierFlags.contains(.command) {self.held=[];return e}
            if e.modifierFlags.contains(.shift){self.held.insert("shift")}else{self.held.remove("shift")}
            if e.type == .flagsChanged {return e}
            if let n=([18:0,19:1,20:2,21:3] as [UInt16:Int])[e.keyCode] {
                self.views.selectedSegment=n; self.camera();return nil
            }
            guard let k=mappings[e.keyCode],k != "reset",k != "v" else{return e}
            if e.type == .keyDown{self.held.insert(k)} else {self.held.remove(k)}
            self.sendKeys()
            return nil
        }
        Timer.scheduledTimer(withTimeInterval:0.06,repeats:true){[weak self] _ in self?.sendKeys()}
        if audit {
            print("Starting private simulator")
            fflush(stdout)
            Timer.scheduledTimer(withTimeInterval:300,repeats:false){_ in print("TIMEOUT");app.terminate(nil)}
            next.performClick(nil)
        } else {
            win.makeKeyAndOrderFront(nil)
            app.activate(ignoringOtherApps:true)
        }
    }
    func ui(){
        let edit=phase=="init" || phase=="end"
        next.isEnabled=edit;mode.isEnabled=edit;seed.isEnabled=edit;demo.isEnabled=edit
        play.isEnabled=phase=="ready"
        finish.isEnabled=phase=="play" || phase=="ready"
        views.isEnabled=phase=="ready" || phase=="play" || phase=="end"
        status.stringValue=["init":"Только симуляция","busy":"Загрузка Isaac Sim","ready":"Готово к старту","play":"Попытка идёт","settling":"Итоговая укладка","end":"Попытка завершена","lost":"Нет связи"][phase] ?? ""
    }
    @objc func loadLayout(){
        guard let n=Int(seed.stringValue),n>=0,n<=2147483647 else {info.stringValue="Введите целое число от 0 до 2147483647.";return}
        win.makeFirstResponder(nil)
        if !started {started=true;link.start()}
        photo.image=nil;phase="busy";stopping=false;ui()
        info.stringValue="Подключение к серверу и прогрев камер…"
        link.send(["start",["ornaments","snowmen","gifts","ring","tree"][mode.selectedSegment],n,demo.state == .on])
        camera()
    }
    @objc func camera(){link.send(["camera",views.selectedSegment])}
    @objc func begin(){held=[];win.makeFirstResponder(nil);link.send(["play"])}
    @objc func done(){
        stopping=true;held=[];phase="settling";ui();link.send(["finish"])
    }
    func sendKeys(){
        guard phase=="play" else{return}
        if !win.isKeyWindow || ProcessInfo.processInfo.systemUptime-last>0.6 {held=[]}
        link.send(["keys"]+held.sorted())
    }
    func receive(_ s:Sample,_ img:Data){
        last=ProcessInfo.processInfo.systemUptime
        if !img.isEmpty {
            if s.view==views.selectedSegment {photo.image=NSImage(data:img)}
            link.send(["ack"])
        }
        if phase=="busy" && s.state=="end"{return}
        if stopping && s.state != "end" {return}
        phase=s.state
        ui()
        let text=["tree":"Под ёлку","ring":"Кольцо","snowmen":"Снеговики","ornaments":"Шары и звезда"][s.mode] ?? s.mode
        let timer=clockText(Int(s.time_s))+" / "+clockText(s.limit_s)
        if audit {
            if phase=="ready" && checkpoint==0 && photo.image != nil {
                checkpoint=1
                print("Camera decoded",photo.image!.size,"gifts",s.maximum,s.mode,s.seed,"timer",timer)
                fflush(stdout)
                play.performClick(nil)
            } else if phase=="play" && checkpoint==1 && s.tick>=10 {
                checkpoint=2
                finish.performClick(nil)
            } else if phase=="end" && checkpoint==2 && s.result?.status=="finished" && s.tick>=260 {
                print("PANEL_OK",s.tick,s.result!.score)
                fflush(stdout)
                app.terminate(nil)
            }
        }
        if let r=s.result {
            let title=r.status=="tree_fell" ? "Ёлка упала" : (r.status=="time_limit" ? "Время вышло":text)
            let outcome = ["partial":"Частично","complete":"Полностью","empty":"Без очков"][r.outcome ?? ""] ?? ""
            let speed = r.score_time_s.map { String(format:"   ·   %.2f с",$0) } ?? ""
            let align = r.alignment_fraction.map { String(format:"   ·   Выровнено %.0f%%",$0*100) } ?? ""
            info.stringValue="\(title)   ·   \(outcome)   ·   \(r.score) из \(s.maximum)"+speed+align
        } else {
            info.stringValue=String(format:"%@   ·   %@   ·   %.1f мм   %@",text,timer,s.width*1000,s.blocked ? "Стоп":"")
        }
    }
    func windowWillClose(_ n:Notification){app.terminate(nil)}
    func windowDidResignKey(_ n:Notification){held=[];sendKeys()}
    func applicationWillTerminate(_ n:Notification){if started {link.close()}}
}
signal(SIGPIPE,SIG_IGN)
app.setActivationPolicy(audit ? .prohibited : .regular)
let desk=Desk()
app.delegate=desk
app.run()
