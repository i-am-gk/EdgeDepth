// Hand-implemented colormap LUTs (256 entries) from published control stops.
type Stop=[number,[number,number,number]];
const STOPS:Record<string,Stop[]> = {
 inferno:[[0,[0,0,4]],[.25,[87,16,110]],[.5,[188,55,84]],[.75,[249,142,9]],[1,[252,255,164]]],
 turbo:[[0,[48,18,59]],[.25,[70,107,227]],[.5,[26,196,140]],[.75,[249,201,50]],[1,[122,4,3]]],
 viridis:[[0,[68,1,84]],[.25,[59,82,139]],[.5,[33,145,140]],[.75,[94,201,98]],[1,[253,231,37]]],
 grayscale:[[0,[0,0,0]],[1,[255,255,255]]],
};
export type ColormapName = keyof typeof STOPS;
export function lut(name:ColormapName):Uint8ClampedArray{
  const stops=STOPS[name], out=new Uint8ClampedArray(256*3);
  for(let i=0;i<256;i++){ const t=i/255; let a=stops[0],b=stops[stops.length-1];
    for(let s=0;s<stops.length-1;s++) if(t>=stops[s][0]&&t<=stops[s+1][0]){a=stops[s];b=stops[s+1];break;}
    const f=b[0]===a[0]?0:(t-a[0])/(b[0]-a[0]);
    for(let c=0;c<3;c++) out[i*3+c]=a[1][c]+(b[1][c]-a[1][c])*f; }
  return out;
}
export function colorizeCanvas(canvas:HTMLCanvasElement, img:CanvasImageSource, w:number, h:number, name:ColormapName){
  canvas.width=w; canvas.height=h;
  const ctx=canvas.getContext("2d"); if(!ctx) return;
  ctx.drawImage(img,0,0,w,h);
  const d=ctx.getImageData(0,0,w,h), L=lut(name), px=d.data;
  for(let i=0;i<px.length;i+=4){ const g=px[i]; px[i]=L[g*3]; px[i+1]=L[g*3+1]; px[i+2]=L[g*3+2]; px[i+3]=255; }
  ctx.putImageData(d,0,0);
}
