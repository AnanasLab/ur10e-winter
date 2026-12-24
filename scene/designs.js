const colors=['#123e52','#b53735','#285748','#294a85','#007453','#a72139'], gold='#edc475',cream='#fff1d3'
const tau=Math.PI*2
function decoration(t,style){
 const tex=document.createElement('canvas');tex.width=tex.height=1024;const c=tex.getContext('2d')
 const box=(x,y,w,h,f)=>{c.fillStyle=f;c.fillRect(x,y,w,h)}
 const circle=(x,y,r,f)=>{c.fillStyle=f;c.beginPath();c.arc(x,y,r,0,tau);c.fill()}
 function sparkle(x,y,l,f){c.fillStyle=f;c.beginPath();for(let j=0;j<8;j++){let r=j%2?l*.18:l;c.lineTo(x+r*Math.cos(j*tau/8),y+r*Math.sin(j*tau/8))}c.closePath();c.fill()}
 let state=4672+t,rand=()=>((state=Math.imul(1664525,state)+1013904223>>>0)/4294967296)
 box(0,0,1024,1024,colors[t])
 for(let i=0;i<290;i++)circle(1024*rand(),1024*rand(),1+rand()*4,'#fcf4c688')
 for(let j=0;j<40;j++)sparkle(rand()*1024,rand()*1024,10+32*rand(),j%2?cream:gold)
 if(t===0){
   c.translate(512,490);c.rotate(-.61)
   box(-860,52,1800,890,'#105f64')
   for(let i=-800;i<800;i+=47)for(let j=200;j<900;j+=52){c.strokeStyle='#ebcf8e99';c.lineWidth=3;c.beginPath();c.arc(i+((j-200)%104?23:0),j,39,Math.PI,2*Math.PI);c.stroke()}
   for(let i=0;i<3;i++){let y=48+i*35;box(-900,y,1800,37,'#0a353a');box(-900,y,1800,28,'#318584');box(-900,y,1800,6,gold)}
   circle(195,92,95,'#9b1729');circle(195,92,78,'#d9483c');sparkle(195,92,58,gold)
 }
 if(t===1){
   for(let i=0;i<7;i++){const x=(i+.5)*1024/7;circle(x,82,16,cream);circle(x,941,16,cream)}
 }
 if(t===2||t===3||t===5){
  const x=540, y=405
  circle(x+182,y-178,99,gold)
  for(let j=0;j<3;j++){
   c.fillStyle=['#8dbeb5','#e9f1df','#fffbef'][j];c.beginPath();c.moveTo(-30,1030)
   for(let i=-30;i<1060;i++)c.lineTo(i,576+j*103+Math.sin(i/189+j*2)*68)
   c.lineTo(1100,1050);c.fill()
   if(j<2)for(let i=0;i<10;i++){
    let a=rand()*860+80,b=576+j*103+Math.sin(a/189+j*2)*68+6,u=rand()*145+76
    for(let z=0;z<3;z++){c.fillStyle=['#0c423f','#215c57'][j];c.beginPath();c.moveTo(a,b-u+z*u*.23);c.lineTo(a-u*.2-z*9,b-u*.46+z*u*.23);c.lineTo(a+u*.2+z*9,b-u*.46+z*u*.23);c.fill()}}
   }
  if(t===3){box(284,474,192,136,'#a5282a');box(316,503,44,52,gold);box(393,503,47,52,gold);c.fillStyle=cream;c.beginPath();c.moveTo(240,475);c.lineTo(381,350);c.lineTo(520,475);c.fill()}
 }
 if(t===4){
   for(let i=0;i<4;i++){let y=218+i*181
    c.strokeStyle=gold;c.lineWidth=10;c.beginPath()
    for(let x=0;x<=1024;x++)c.lineTo(x,y+Math.sin(x/84+i)*45)
    c.stroke()
    for(let x=91+i*14;x<1024;x+=141){let v=y+Math.sin(x/84+i)*45;circle(x,v+27,32,gold);circle(x,v+27,25,'#c31f38');circle(x-10,v+16,6,cream)}
   }
 }

 if(style!=='plain'){
   c.resetTransform();
   const col=['#ffcb55','#e12631','#fff3cd','#167253','#86daf2'][style];
   for (const [width,fill] of [[112,'#6b3328'],[106,col],[90,cream],[78,col]]){
     box(512-width/2,0,width,1024,fill); box(0,512-width/2,1024,width,fill)
   }
 }
 return tex.toDataURL('image/png')
}
