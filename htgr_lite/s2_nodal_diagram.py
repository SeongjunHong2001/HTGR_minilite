"""Draw the S2 meshes and hydraulic graph from the instantiated solver."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from htgr_lite.minilite.sim import Simulation

OUT = Path('output') / 'diagrams'
GAS='#d4e8f7'; SOL='#e6d3a7'; FUEL='#efa463'; STEEL='#b7c7ce'; WATER='#c4dfc7'; SURF='#edb2a7'; HOT='#f4d5c5'
INK='#1b3641'; TEAL='#166762'; SUB='#425a64'
def build(case,stem):
    sim=Simulation(case=case); grid=sim.core.model; loop=sim.loop; walls={w.name:w for w in sim.structures}
    z=sim.geometry.core_faces; dual='outer_reflector_2' in grid.rings
    root=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1680 2110',width='1680',height='2110')
    def tag(kind,**a):return ET.SubElement(root,kind,{k.replace('_','-'):str(v) for k,v in a.items()})
    ET.SubElement(root,'title').text=f'MHTGR-350 | {case} | Geometry and nodalization'
    def rect(x,y,w,h,c,edge='#809399'):
        return tag('rect',x=x,y=y,width=w,height=h,fill=c,stroke=edge,stroke_width=.8)
    def text(x,y,v,size=15,bold=False,anchor='start',color=INK):
        tag('text',x=x,y=y,font_size=size,font_family='Malgun Gothic, Arial, sans-serif',font_weight=700 if bold else 400,text_anchor=anchor,fill=color).text=str(v)
    def line(x1,y1,x2,y2,c='#bdcbce'):
        tag('line',x1=x1,x2=x2,y1=y1,y2=y2,stroke=c,stroke_width=1)
    def panel(x,y,w,h,label):
        rect(x,y,w,h,'#ffffff');text(x+18,y+29,label,20,True,color=TEAL)
    seen={}; shown_edges=set()
    def cell(x,y,w,h,c,i):
        name=sim.state_names[i];assert name not in seen and min(w,h)>0
        seen[name]=(x,y,w,h);r=rect(x,y,w,h,c)
        r.set('data-state',name);ET.SubElement(r,'title').text=name
    def strip(x,w,faces,ids,c):
        assert len(faces)==len(ids)+1
        for i,a,b in zip(ids,faces[:-1],faces[1:],strict=True):
            cell(x,min(Y(a),Y(b)),w,abs(Y(a)-Y(b)),c,i)
    def row(x,y,w,h,ids,c):
        ids=np.atleast_1d(ids).ravel()
        for j,i in enumerate(ids):cell(x+w*j/len(ids),y,w/len(ids),h,c,i)
    def band(key):return sim.core.cells[grid.slices[key]]
    def Y(v):return 735-30*v
    rect(0,0,1680,1950,'white','none')
    text(40,54,'MHTGR-350  |  Primary System Nodalization',36,True)
    text(40,86,f'{case}    ·    {sim.size} temperature states    ·    {len(loop.names)} primary helium states',19,color=TEAL)
    text(40,117,'세로축은 RPV bottom 기준 고도입니다. Mesh 열의 폭은 판독용이며, 실제 반경 비율은 아래 Radial geometry에 표시했습니다.',16)
    panel(38,143,1090,614,'Reactor Pressure Vessel   /   Axial mesh')
    panel(1144,143,500,1024,'Steam Generator   /   Axial mesh')
    for x,right,lo,hi in [(90,1109,0,18),(1192,1620,-12,16)]:
        for val in range(lo,hi+1,2):
            line(x,Y(val),right,Y(val),'#e5e9e8');text(x-6,Y(val)+4,val,12,anchor='end',color=SUB)
        text(x,197,'z [m]',12)
    # Widths below separate inventories; their x positions are not physical radii.
    text(106,243,'Solid mesh  ·  representative columns',17,True);text(610,243,'Parallel helium paths',17,True)
    text(106,267,'B = Block, C = Compact. 각 열의 숫자는 해당 연료 유로 번호입니다.',13)
    x=107;cols=[('CR',('inner_reflector',),36,SOL)]
    for k,node in sim.geometry.fuel_channels.items():
        cols.extend([(f'B{node}',(k,'block'),40,SOL),(f'C{node}',(k,'fuel'),39,FUEL)])
    cols+=[('R1' if dual else 'OR',('outer_reflector',),41,SOL)]
    if dual:cols.append(('R2',('outer_reflector_2',),41,SOL))
    cols += [(f'P{i}', (name,), 18, SOL) for i, name in enumerate(grid.permanent_shells, 1)]
    cols.append(('CB', ('core_barrel',), 28, STEEL))
    for label,key,w,c in cols:
        indices=band(key)
        if key[-1]=='fuel':
            layers=np.flatnonzero(grid.by_label[key[0]].fuel); assert np.all(np.diff(layers)==1)
            bounds=z[layers[0]:layers[-1]+2]
        else:bounds=z
        strip(x,w,bounds,indices,c);text(x+w/2,Y(z[0])-9,label,12,True,'middle'); x+=w+2
    fuel_nodes=list(sim.geometry.fuel_channels.values())
    channels=[*fuel_nodes,*sim.geometry.bypass_paths]
    pitch = min(28, 325 / len(channels))
    for j,k in enumerate(channels):
        x=615+j*pitch;strip(x,pitch-3,z,loop.cells[k],GAS)
        text(x+(pitch-3)/2,Y(z[0])-9,k if k in fuel_nodes else f'G{j-len(fuel_nodes)+1}',11,True,'middle')
    # Buses denote the common plenum ports. No separate axial volume is implied.
    first = 615 + (pitch - 3)/2
    last = first + pitch*(len(channels)-1)
    for yy,sgn,port in [(Y(z[0])-35,1,'150  Upper plenum'),(Y(z[-1])+19,-1,'230  Lower plenum')]:
        line(first,yy,last,yy,TEAL)
        for j in range(len(channels)):
            xx=first+pitch*j
            if sgn>0:line(xx,yy,xx,yy+14,TEAL)
            else:line(xx,yy,xx,Y(z[-1]),TEAL)
            tag('circle',cx=xx,cy=yy,r=2.2,fill=TEAL)
        text((first+last)/2,yy+(-9 if sgn>0 else 19),port,13,True,'middle',TEAL)
    strip(946,31,sim.core.vessel_faces,loop.cells['140'],GAS)
    strip(996,40,sim.core.vessel_faces,sim.core.vessel,STEEL)
    for name in ['HS-07_lower','HS-07_upper']:
        w=walls[name]
        width = 40 / w.cells.shape[1]
        for j, cells in enumerate(w.cells.T):
            strip(996 + width*j, width, w.vessel_elevations, cells, STEEL)
    text(961,Y(13.59)-9,'140',12,True,'middle')
    text(1048,222,'HS-07',13,True);text(1048,241,'RPV wall',12)
    text(109,703,'CR  Central reflector     OR  Outer reflector     R1 / R2  Replaceable reflector rows',13)
    text(109,723,'PR  Permanent reflector     CB  Core barrel',13)
    text(109,741,'Fuel compact는 4–13층에만 배치됩니다. 그래프에 표시한 140과 HS-07은 Core와 별도의 5층 Mesh를 사용합니다.',13)
    # SG topology and axial distribution use the actual solver face order.
    text(1210,246,'Primary / solid / secondary',17,True)
    text(1210,276,'310 + 320 ↔ HS-12 ↔ 500',15)
    text(1210,304,'340은 별도의 Return path입니다.',14)
    sf=np.r_[sim.geometry.cells['310']['faces'][0],sim.geometry.cells['320']['faces']]
    for x,w,ids,c,lab in [(1212,74,sim.sg.cells,HOT,'310 / 320'),(1293,56,sim.sg.wall,STEEL,'HS-12'),(1356,56,sim.sg.water,WATER,'500')]:
        strip(x,w,sf,ids,c);text(x+w/2,Y(sf[0])-9,lab,12,True,'middle')
    f=sim.geometry.cells['340']['faces'];strip(1450,48,f,loop.cells['340'],GAS)
    for j in range(3):strip(1515+21*j,21,f,walls['HS-13'].cells[:,j],STEEL)
    text(1474,Y(f[-1])-10,'340',14,True,'middle');text(1546,Y(f[-1])-10,'HS-13',14,True,'middle')
    for end,label in [(sf[0],'300  SG inlet'),(sf[-1],'330  SG outlet')]:
        yy=Y(end)+(-37 if end==sf[0] else 27)
        text(1212,yy,label,13,True,color=TEAL)
    text(1211,1145,'HS-12와 500은 같은 번호끼리 열을 교환합니다.',13)
    panel(38,775,1090,392,'Component details   /   Local node grids')
    text(56,831,'여기서는 각 장치의 Cell 수와 배열 방향을 표시합니다. 이 상자에는 고도축을 적용하지 않습니다.',14)
    def entry(x,y,label,ids,c,nrow=1):
        text(x,y,label,13,True);a=np.asarray(ids).reshape(nrow,-1)
        for j,r in enumerate(a):row(x,y+8+j*22/nrow,160,22/nrow,r,c)
    for j,(k,lab,c) in enumerate([('150','150  Upper plenum',GAS),('230','230  Lower plenum',HOT),('130','130  RV inlet / MCSS',GAS),('110','110  MC discharge',GAS),('350','350  MC inlet / MLSV',GAS),('300','300  SG inlet',HOT),('330','330  SG outlet',GAS),('120','120  Cold annulus',GAS),('240','240  Hot duct',HOT),('400','400  SCHE',GAS)]):
        entry(56+j%5*209,865+j//5*58,lab,loop.cells[k],c)
    duct_cells = walls['HS-11'].cells
    for j,(lab,ids,c,nrow) in enumerate([('HS-10  Upper head',walls['HS-10'].cells,STEEL,1),('UPTPS  Side shield',walls['HS-07_upper'].shield.cells,SOL,1),('HS-11  Duct wall',duct_cells,STEEL,duct_cells.shape[0]),('RCCS  Panel',[sim.core.panel],WATER,1),('Stagnant  Barrel / RPV',loop.cells['barrel_rpv_gap'],GAS,1),('Stagnant  UPTPS',loop.cells['uptps_upper_space'],GAS,1)]):
        entry(56+j%5*209,981+j//5*58,lab,ids,c,nrow)
    for j, (name, label) in enumerate([('HS-09_floor', 'Plenum floor'), ('HS-09_lower_head', 'Lower head')]):
        if name in walls:
            entry(265+209*j, 1105, label, walls[name].cells, STEEL)
    if grid.surface_gaps:
        surfaces=[('R1  Outer face',('outer_reflector','face_out')),('R2  Inner face',('outer_reflector_2','face_in')),('PR  Outer face',('permanent_reflector','face_out')),('CB  Inner face',('core_barrel','face_in'))]
        for j,(lab,key) in enumerate((lab,key) for lab,key in surfaces if key in grid.slices):
            entry(265+j*209,1039,lab,band(key),SURF)
        text(55,1081,'Surface nodes는 각 띠에서 왼쪽부터 Axial level 1–17에 대응합니다. 각 Surface의 열용량은 0입니다.',14)
    text(55,1139,f'HS-11은 Axial {duct_cells.shape[0]} × Radial {duct_cells.shape[1]}입니다. Hot duct와 Cold annulus는 같은 z = 1.58 m에서 서로 반대 방향으로 흐릅니다.',14)
    panel(38,1186,1606,300,'Hydraulic connectivity   /   Rated flow direction')
    edges=[tuple(v[:3]) for v in loop.active_connections]
    def route(x,y,labels,txt):
        chosen=[e for e in edges if any(e[0]==p or e[0].startswith(p+'.') for p in labels)]
        assert chosen
        for e in chosen:assert e not in shown_edges;shown_edges.add(e)
        item=tag('g');ET.SubElement(item,'title').text='\n'.join(f'{i}   {a} → {b}' for i,a,b in chosen)
        text(x,y,txt,15);item.append(root[-1]);root.remove(root[-1])
    route(58,1253,['J19','J01','J02','J03','J04','J05'],'350 → J19 → 100 Main circulator → J01 → 110 → J02 → 120 → J03 → 130 → J04 → 140 → J05 → 150')
    route(58,1285,['J06','J07','J09','J10'],'150 → ' + ' / '.join(fuel_nodes) + ' → 230')
    route(58,1317,['J08','J11'],'150 → J08.* → G1–G'+str(len(sim.geometry.bypass_paths))+' → J11.* → 230     |     각 Bypass path는 두 Plenum을 독립적으로 연결합니다.')
    route(58,1349,['J12','J13','J14','J15','J16','J17','J18'],'230 → J12 → 240 → J13 → 300 → J14 → 310 → J15 → 320 → J16 → 330 → J17 → 340 → J18 → 350')
    route(58,1381,['J20','J21','J22','J23'],'230 → J20 → 400 SCHE → J21 → 410 SCS circulator → J22 → 420 Isolation valve → J23 → 130     |     S2에서는 SCS가 기동하지 않습니다.')
    route(58,1413,['barrel_rpv_gap','uptps_upper_space'],'150 → Barrel / RPV stagnant helium     ·     150 → UPTPS stagnant helium     |     두 체적은 각각 150에 연결됩니다.')
    names=[f'G{i+1}  {k.split(".")[-1]}' for i,k in enumerate(sim.geometry.bypass_paths)]
    for j in range(0,len(names),4):text(58,1446+(j//4)*23,'     ·     '.join(names[j:j+4]),14,True,color=TEAL)
    assert shown_edges==set(edges)
    expected={(j,a,b) for j,a,b in [
        ('J19','350','100'),('J01','100','110'),('J02','110','120'),('J03','120','130'),
        ('J04','130','140'),('J05','140','150'),('J12','230','240'),('J13','240','300'),
        ('J14','300','310'),('J15','310','320'),('J16','320','330'),('J17','330','340'),
        ('J18','340','350'),('J20','230','400'),('J21','400','410'),('J22','410','420'),('J23','420','130')]}
    for node in fuel_nodes:
        assert any(a == '150' and b == node for _, a, b in edges)
        assert any(a == node and b == '230' for _, a, b in edges)
        expected.update(e for e in edges if (e[1], e[2]) in [('150', node), (node, '230')])
    for k in sim.geometry.bypass_paths:
        expected.update([('J08.'+k,'150',k),('J11.'+k,k,'230')])
    expected.update((k,'150',k) for k in ('barrel_rpv_gap','uptps_upper_space'))
    assert expected==set(edges)
    panel(38,1505,1606,397,'Radial geometry   /   Equivalent cylindrical model')
    text(58,1561,'공통 반경 척도입니다. 아래 막대는 실행 모델의 치수를 사용합니다. CB와 RPV 사이에는 Riser와 Barrel–RPV gap이 있습니다.',15)
    regions = [('CR', grid.ring_bounds['inner_reflector']),
               ('Fuel · ' + ' / '.join(fuel_nodes), (grid.fuel_ri, grid.fuel_ro)),
               ('R1' if dual else 'OR', grid.ring_bounds['outer_reflector'])]
    if dual:
        regions.append(('R2', grid.ring_bounds['outer_reflector_2']))
    regions.extend((f'P{i}', grid.ring_bounds[name]) for i, name in enumerate(grid.permanent_shells, 1))
    regions.extend([('CB', grid.ring_bounds['core_barrel']), ('RPV', (sim.core.ri, sim.core.ro))])
    for k,(a,b) in regions:
        x=65+410*a;ww=410*(b-a);rect(x,1580,ww,31,STEEL if k in ['CB','RPV'] else SOL);text(x+ww/2,1601,k,12,True,'middle')
    for j in range(7):
        x=65+410*j/2;line(x,1612,x,1620);text(x,1637,f'{j/2:g}',12,anchor='middle')
    text(1510,1637,'r [m]',14)
    a=grid.ring_bounds['permanent_reflector'][1]; b=grid.ring_bounds['core_barrel'][0]
    if dual:
        r1, r2 = grid.ring_bounds['outer_reflector'][1], grid.ring_bounds['outer_reflector_2'][0]
        text(58,1675,f'R1 / R2 interface   {r1:.4f}–{r2:.4f} m  ({1000*(r2-r1):.1f} mm)     ·     PR / CB interface   {a:.4f}–{b:.4f} m  ({1000*(b-a):.1f} mm)',16,True)
    else:text(58,1675,'OR   1.743–2.413 m     ·     PR / CB interface   %.4f–%.4f m  (%.1f mm)'%(a,b,1000*(b-a)),16,True)
    text(58,1711,'Axial geometry     Core mesh  1.9356–13.4339 m     ·     Active fuel  3.9181–11.8480 m     ·     Riser  0.8500–13.5900 m',16)
    text(58,1748,'Physical interpretation     Hexagonal block과 Control rod hole은 등가 Ring과 Flow path로 묶었습니다. 그림의 Cell은 실제 Block 하나와 일대일로 대응하지 않습니다.',15)
    msg=('Outer reflector의 첫 열 두께는 Block pitch로 환산했고 둘째 열은 나머지 단면을 사용합니다. 실제 두 번째 열은 원주 일부에만 존재합니다.' if dual else 'Outer reflector 전폭에 축층별 온도 하나를 사용합니다. 두 교체형 열 사이의 온도차는 이 모델에서 구분할 수 없습니다.')
    text(58,1783,msg,15)
    text(58,1818,'Plenum은 집중 체적입니다. 예를 들어 150의 Port elevations는 13.5900 / 13.4339 m, Volume center는 14.8059 m이며 각각 다른 물리량입니다.',15)
    for j,(col,lab) in enumerate([(GAS,'Helium'),(HOT,'Hot-side helium'),(SOL,'Graphite / shield'),(FUEL,'Fuel compact'),(STEEL,'Wall / barrel'),(WATER,'Panel / inventory'),(SURF,'Surface')]):
        x=58+j*221;rect(x,1852,24,17,col);text(x+32,1867,lab,14)
    panel(38,1920,1606,142,'Physical fidelity   /   Benchmark cross-check')
    text(58,1981,'Axial extent  ·  Solver는 Reflector ring을 11.4983 m에 걸쳐 적층합니다. Benchmark의 10.7 m는 Core support pedestal 위의 Reflector column 높이입니다.',15)
    text(58,2010,'두 길이의 경계가 달라 차이 0.80 m를 그대로 치수 오차로 해석할 수 없습니다. Support 구간의 재료·체적 분담을 따로 확인해야 합니다.',15)
    text(58,2040,'Control rod hole은 Helium path로 표현합니다. Reflector의 Solid mass는 해당 높이에서 고체에 속하는 단면적으로 계산합니다.',15)
    text(40,2090,'Source   mhtgr350.inp  ·  runtime geometry  ·  solver state_names     |     Node에 마우스를 올리면 Solver state를 확인할 수 있습니다.',14,color=SUB)
    assert set(seen)==set(sim.state_names) and len(seen)==sim.size
    # Distinct states must not overlap on the drawing, including in the details.
    boxes=list(seen.items())
    for j,(ka,(x,y,w,h)) in enumerate(boxes):
        for kb,(a,b,c,d) in boxes[:j]:
            assert min(x+w,a+c)-max(x,a)<1e-6 or min(y+h,b+d)-max(y,b)<1e-6,(ka,kb)
    OUT.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(OUT/(stem+'.svg'),encoding='utf-8',xml_declaration=True)
    print(case,len(seen),len(shown_edges),'non-overlapping states; all active connections indexed')
if __name__=='__main__':
    build('s2-reflector-combined','MHTGR-350_S2_보완형_노드화도')
    build('s2','MHTGR-350_S2_기본_노드화도')
