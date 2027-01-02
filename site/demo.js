function safeText(v){const el=document.createElement('span');el.textContent=v;return el.innerHTML}

async function copyCode(id,btn){try{await navigator.clipboard.writeText(document.getElementById(id).firstChild.textContent.trim());btn.textContent='Copied'}catch{btn.textContent='Select text to copy'}}

    
        const rows=[['codefix','heuristic','0.0%','0.534','0.658','6.20','0.0%'],['codefix','random','0.0%','0.172','0.280','5.40','0.0%'],['tooluse','heuristic','0.0%','-0.029','0.007','1.80','0.0%'],['tooluse','random','0.0%','-0.124','0.000','6.20','0.0%'],['web','heuristic','100.0%','0.782','1.000','10.90','0.0%'],['web','random','0.0%','-0.092','0.000','4.60','0.0%']];
        function filterEnv(e,b){document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));if(b)b.classList.add('active');const l=e==='all'?rows:rows.filter(r=>r[0]===e);document.getElementById('eval-body').innerHTML=l.map(r=>`<tr>${r.map((c,i)=>`<td class="mono" style="${i===2&&c==='100.0%'?'color:var(--ok);font-weight:700':''}">${c}</td>`).join('')}</tr>`).join('');}
        filterEnv('all');
        
  