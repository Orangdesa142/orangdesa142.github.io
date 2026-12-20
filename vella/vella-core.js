/* Otak Vella: transformer kecil beneran.
   Sama keluarga arsitekturnya dengan AI gede — embedding kata/huruf +
   posisi, perhatian (attention) banyak kepala, sisa (residual), MLP,
   dilatih menebak huruf berikutnya dengan Adam — tapi sangat kecil:
   2 lapis, lebar 32, 4 kepala, ingat 24 huruf. Bukan AI gede, dan
   kepintarannya cuma dari contoh yang kita kasih.
   Dipakai bareng oleh halaman HP dan komputer Lyli (Node), jadi satu
   otak yang sama. */
"use strict";
(function(root){
function M(r,c,data){this.r=r;this.c=c;this.d=data||new Float32Array(r*c);this.g=new Float32Array(r*c);this._p=[];this._b=null}
function op(r,c,parents,isi,balik){var o=new M(r,c);isi(o);o._p=parents;o._b=function(){balik(o)};return o}
function matmul(A,B){return op(A.r,B.c,[A,B],function(o){
  for(var i=0;i<A.r;i++)for(var k=0;k<A.c;k++){var a=A.d[i*A.c+k];if(!a)continue;
   for(var j=0;j<B.c;j++)o.d[i*B.c+j]+=a*B.d[k*B.c+j]}},
 function(o){var i,j,k;
  for(i=0;i<A.r;i++)for(k=0;k<A.c;k++){var s=0;for(j=0;j<B.c;j++)s+=o.g[i*B.c+j]*B.d[k*B.c+j];A.g[i*A.c+k]+=s}
  for(k=0;k<A.c;k++)for(j=0;j<B.c;j++){var s2=0;for(i=0;i<A.r;i++)s2+=A.d[i*A.c+k]*o.g[i*B.c+j];B.g[k*B.c+j]+=s2}})}
function add(A,B){return op(A.r,A.c,[A,B],function(o){for(var i=0;i<o.d.length;i++)o.d[i]=A.d[i]+B.d[i]},
 function(o){for(var i=0;i<o.d.length;i++){A.g[i]+=o.g[i];B.g[i]+=o.g[i]}})}
function addBias(A,b){return op(A.r,A.c,[A,b],function(o){
  for(var i=0;i<A.r;i++)for(var j=0;j<A.c;j++)o.d[i*A.c+j]=A.d[i*A.c+j]+b.d[j]},
 function(o){for(var i=0;i<A.r;i++)for(var j=0;j<A.c;j++){A.g[i*A.c+j]+=o.g[i*A.c+j];b.g[j]+=o.g[i*A.c+j]}})}
function tanhM(A){return op(A.r,A.c,[A],function(o){for(var i=0;i<o.d.length;i++)o.d[i]=Math.tanh(A.d[i])},
 function(o){for(var i=0;i<o.d.length;i++)A.g[i]+=o.g[i]*(1-o.d[i]*o.d[i])})}
function scale(A,s){return op(A.r,A.c,[A],function(o){for(var i=0;i<o.d.length;i++)o.d[i]=A.d[i]*s},
 function(o){for(var i=0;i<o.d.length;i++)A.g[i]+=o.g[i]*s})}
function transpose(A){return op(A.c,A.r,[A],function(o){
  for(var i=0;i<A.r;i++)for(var j=0;j<A.c;j++)o.d[j*A.r+i]=A.d[i*A.c+j]},
 function(o){for(var i=0;i<A.r;i++)for(var j=0;j<A.c;j++)A.g[i*A.c+j]+=o.g[j*A.r+i]})}
function sliceCols(A,a,b){return op(A.r,b-a,[A],function(o){
  for(var i=0;i<A.r;i++)for(var j=a;j<b;j++)o.d[i*(b-a)+j-a]=A.d[i*A.c+j]},
 function(o){for(var i=0;i<A.r;i++)for(var j=a;j<b;j++)A.g[i*A.c+j]+=o.g[i*(b-a)+j-a]})}
function concatCols(list){var c=list.reduce(function(s,x){return s+x.c},0);
 return op(list[0].r,c,list,function(o){var off=0;list.forEach(function(A){
   for(var i=0;i<A.r;i++)for(var j=0;j<A.c;j++)o.d[i*c+off+j]=A.d[i*A.c+j];off+=A.c})},
 function(o){var off=0;list.forEach(function(A){
   for(var i=0;i<A.r;i++)for(var j=0;j<A.c;j++)A.g[i*A.c+j]+=o.g[i*c+off+j];off+=A.c})})}
function gather(E,idx){return op(idx.length,E.c,[E],function(o){
  idx.forEach(function(t,i){o.d.set(E.d.subarray(t*E.c,t*E.c+E.c),i*E.c)})},
 function(o){idx.forEach(function(t,i){for(var j=0;j<E.c;j++)E.g[t*E.c+j]+=o.g[i*E.c+j]})})}
function softmaxCausal(A){return op(A.r,A.c,[A],function(o){
  for(var i=0;i<A.r;i++){var m=-1e9,j;for(j=0;j<=i;j++)m=Math.max(m,A.d[i*A.c+j]);
   var s=0;for(j=0;j<=i;j++){o.d[i*A.c+j]=Math.exp(A.d[i*A.c+j]-m);s+=o.d[i*A.c+j]}
   for(j=0;j<=i;j++)o.d[i*A.c+j]/=s}},
 function(o){for(var i=0;i<A.r;i++){var dot=0,j;
   for(j=0;j<=i;j++)dot+=o.g[i*A.c+j]*o.d[i*A.c+j];
   for(j=0;j<=i;j++)A.g[i*A.c+j]+=o.d[i*A.c+j]*(o.g[i*A.c+j]-dot)}})}
function ceLoss(L,target){var n=L.r,probs=new Float32Array(L.d.length);
 return op(1,1,[L],function(o){var total=0;
  for(var i=0;i<n;i++){var m=-1e9,j;for(j=0;j<L.c;j++)m=Math.max(m,L.d[i*L.c+j]);
   var s=0;for(j=0;j<L.c;j++){probs[i*L.c+j]=Math.exp(L.d[i*L.c+j]-m);s+=probs[i*L.c+j]}
   for(j=0;j<L.c;j++)probs[i*L.c+j]/=s;
   total+=-Math.log(Math.max(probs[i*L.c+target[i]],1e-9))}
  o.d[0]=total/n},
 function(o){for(var i=0;i<n;i++)for(var j=0;j<L.c;j++)
   L.g[i*L.c+j]+=o.g[0]*(probs[i*L.c+j]-(j===target[i]?1:0))/n})}
function rmsNorm(A){var skala=[];
 return op(A.r,A.c,[A],function(o){for(var i=0;i<A.r;i++){var s=0,j;
   for(j=0;j<A.c;j++)s+=A.d[i*A.c+j]*A.d[i*A.c+j];
   var r=1/Math.sqrt(s/A.c+1e-5);skala[i]=r;
   for(j=0;j<A.c;j++)o.d[i*A.c+j]=A.d[i*A.c+j]*r}},
 function(o){for(var i=0;i<A.r;i++){var r=skala[i],dot=0,j;
   for(j=0;j<A.c;j++)dot+=o.g[i*A.c+j]*A.d[i*A.c+j];
   for(j=0;j<A.c;j++)A.g[i*A.c+j]+=r*o.g[i*A.c+j]-A.d[i*A.c+j]*r*r*r*dot/A.c}})}
function backward(o){var urut=[],lihat=new Set();
 (function jalan(x){if(lihat.has(x))return;lihat.add(x);x._p.forEach(jalan);urut.push(x)})(o);
 o.g[0]=1;for(var i=urut.length-1;i>=0;i--)if(urut[i]._b)urut[i]._b()}

function acak(r,c,s,rng){var a=new Float32Array(r*c);for(var i=0;i<a.length;i++)a[i]=(rng()*2-1)*s;return new M(r,c,a)}
function buatParams(cfg,V,rng){
 rng=rng||Math.random;var d=cfg.d,F=cfg.mlp,p={};
 p.tok=acak(V,d,.12,rng);p.pos=acak(cfg.ctx,d,.06,rng);
 for(var l=0;l<cfg.layers;l++){var q="L"+l+".";
  ["Wq","Wk","Wv"].forEach(function(n){p[q+n]=acak(d,d,Math.sqrt(1/d),rng);p[q+"b"+n[1]]=new M(1,d)});
  p[q+"Wo"]=acak(d,d,Math.sqrt(1/d)*.6,rng);p[q+"bo"]=new M(1,d);
  p[q+"W1"]=acak(d,F,Math.sqrt(1/d),rng);p[q+"b1"]=new M(1,F);
  p[q+"W2"]=acak(F,d,Math.sqrt(1/F)*.6,rng);p[q+"b2"]=new M(1,d)}
 p.Wh=acak(d,V,Math.sqrt(1/d),rng);p.bh=new M(1,V);return p}

function forward(cfg,p,tokens){
 var t=tokens.length,d=cfg.d,hd=d/cfg.heads;
 var posisi=[];for(var i=0;i<t;i++)posisi.push(i);
 var x=add(gather(p.tok,tokens),gather(p.pos,posisi));
 for(var l=0;l<cfg.layers;l++){var q="L"+l+".";
  var n1=rmsNorm(x),Q=addBias(matmul(n1,p[q+"Wq"]),p[q+"bq"]),K=addBias(matmul(n1,p[q+"Wk"]),p[q+"bk"]),
      Vv=addBias(matmul(n1,p[q+"Wv"]),p[q+"bv"]),kepala=[];
  for(var h=0;h<cfg.heads;h++){
   var skor=scale(matmul(sliceCols(Q,h*hd,(h+1)*hd),transpose(sliceCols(K,h*hd,(h+1)*hd))),1/Math.sqrt(hd));
   kepala.push(matmul(softmaxCausal(skor),sliceCols(Vv,h*hd,(h+1)*hd)))}
  x=add(x,addBias(matmul(concatCols(kepala),p[q+"Wo"]),p[q+"bo"]));
  var m=tanhM(addBias(matmul(rmsNorm(x),p[q+"W1"]),p[q+"b1"]));
  x=add(x,addBias(matmul(m,p[q+"W2"]),p[q+"b2"]))}
 return addBias(matmul(rmsNorm(x),p.Wh),p.bh)}

function Vella(cfg,vocab,params){
 this.cfg=cfg;this.vocab=vocab;this.stoi={};
 var s=this;vocab.forEach(function(c,i){s.stoi[c]=i});
 this.p=params||buatParams(cfg,vocab.length);this.adam=null}
Vella.prototype.encode=function(t){var o=[],s=this;
 for(var i=0;i<t.length;i++)if(s.stoi[t[i]]!==undefined)o.push(s.stoi[t[i]]);return o};
Vella.prototype.syncVocab=function(text){
 var set={},i;for(i=0;i<text.length;i++)set[text[i]]=1;set["\n"]=1;
 this.vocab.forEach(function(c){set[c]=1});
 var baru=Object.keys(set).sort();
 if(baru.join("")===this.vocab.join(""))return;
 var d=this.cfg.d,old=this.stoi,s=this;
 function gede(lama,baris){ /* baris=true: embedding, false: kepala keluaran */
  var o=baris?acak(baru.length,d,.12):acak(d,baru.length,Math.sqrt(1/d));
  baru.forEach(function(c,ix){if(old[c]===undefined)return;
   if(baris)o.d.set(lama.d.subarray(old[c]*d,old[c]*d+d),ix*d);
   else for(var j=0;j<d;j++)o.d[j*baru.length+ix]=lama.d[j*s.vocab.length+old[c]]});
  return o}
 var bh=new M(1,baru.length);
 baru.forEach(function(c,ix){if(old[c]!==undefined)bh.d[ix]=s.p.bh.d[old[c]]});
 this.p.tok=gede(this.p.tok,true);this.p.Wh=gede(this.p.Wh,false);this.p.bh=bh;
 this.vocab=baru;this.stoi={};baru.forEach(function(c,ix){s.stoi[c]=ix});this.adam=null};
Vella.prototype.latihLangkah=function(data,lr){
 var T=this.cfg.ctx,nl=this.stoi["\n"],s=this;
 var mulai=Math.floor(Math.random()*Math.max(1,data.length-1)),tok=[],target=[];
 for(var i=0;i<T;i++){var a=mulai+i;
  tok.push(a<data.length?data[a]:nl);target.push(a+1<data.length?data[a+1]:nl)}
 Object.values(this.p).forEach(function(x){x.g.fill(0)});
 var loss=ceLoss(forward(this.cfg,this.p,tok),target);
 backward(loss);
 if(!this.adam){this.adam={t:0,m:{},v:{}};
  Object.keys(this.p).forEach(function(k){s.adam.m[k]=new Float32Array(s.p[k].d.length);
   s.adam.v[k]=new Float32Array(s.p[k].d.length)})}
 var A=this.adam;A.t++;
 var bc1=1-Math.pow(.9,A.t),bc2=1-Math.pow(.999,A.t);
 Object.keys(this.p).forEach(function(k){var p=s.p[k],m=A.m[k],v=A.v[k];
  if(m.length!==p.d.length){m=A.m[k]=new Float32Array(p.d.length);v=A.v[k]=new Float32Array(p.d.length)}
  for(var i2=0;i2<p.d.length;i2++){var g=Math.max(-5,Math.min(5,p.g[i2]));
   m[i2]=.9*m[i2]+.1*g;v[i2]=.999*v[i2]+.001*g*g;
   p.d[i2]-=(lr||.008)*(m[i2]/bc1)/(Math.sqrt(v[i2]/bc2)+1e-8)}});
 return loss.d[0]};
Vella.prototype.ngomong=function(awal,n,suhu){
 var T=this.cfg.ctx,nl=this.stoi["\n"],ctx=this.encode((awal||"").toLowerCase()),out="";
 if(!ctx.length)ctx=[nl];
 for(var k=0;k<n;k++){
  var L=forward(this.cfg,this.p,ctx.slice(-T)),i=L.r-1,m=-1e9,j,pr=[];
  for(j=0;j<L.c;j++)m=Math.max(m,L.d[i*L.c+j]/suhu);
  var sum=0;for(j=0;j<L.c;j++){pr[j]=Math.exp(L.d[i*L.c+j]/suhu-m);sum+=pr[j]}
  var r=Math.random()*sum,acc=0,pick=L.c-1;
  for(j=0;j<L.c;j++){acc+=pr[j];if(r<=acc){pick=j;break}}
  out+=this.vocab[pick];ctx.push(pick)}
 return out};
Vella.bawaan={ctx:24,d:32,heads:4,layers:2,mlp:64};
Vella.M=M;
if(typeof module!=="undefined")module.exports=Vella;else root.VellaOtak=Vella;
})(this);
