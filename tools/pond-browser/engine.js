// Loaded only after explicit opt-in, in the pond iframe.
const pondBridge=window.pondBridge={active:false,ready:false,frames:0,points:0,zoom:1};
if(typeof Engine==='undefined' || !Engine.isWebGLAvailable(2)){
  pondBridge.error=true;
} else {
  const engine=new Engine({
    executable:new URL('pond',document.currentScript.src).href,
    canvas:document.querySelector('canvas'),canvasResizePolicy:0,focusCanvas:false,
    args:['--audio-driver','Dummy'],ensureCrossOriginIsolationHeaders:false,
    onExit:()=>pondBridge.error=true
  });
  engine.startGame().catch(()=>{pondBridge.error=true});
}
