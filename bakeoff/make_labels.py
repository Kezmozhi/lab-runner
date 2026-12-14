"""Claude's labels for the 200 new bake-off items (headline text), written from my own reading before any model run. Research only."""
import json, hashlib
IDS = """00a9b325b122b88dc3beafa7 014c0e31cf444bed4acd7d01 015f15f00b97b9711d269ada 01a9bc16cfb916de615bd223 050895b3ced8164c47029f9e
07f8e869121b7823018ccf76 0800720e9c1bcdc613971944 0aa88f394f42ea97bfb76e09 0c60790510d43058b44a3c94 10634c7158424512e395071a
10a4a6992650162ee4c147b4 11cb2f442cdfe17a87258f03 123bceed640748d91705150c 125d02b4d51fdc1d5401fcb3 140110ead1cc9f25bc4aa4ca
143b7a3a1ba1736c8670eb99 183402f5a9af2401fb675439 188654d722900b01157bc1d7 1a9fd59d9caf746ca20826c1 1eac8b1e38ac3224d5a938f3
1f90503cabd40bff33fd0094 1fc93fa8fd664da239c8be24 1fd386a1c608ef5ca74ab858 2050a1794a7e361165281e7a 2201ff54014f69d13d30e352
226f45228902793c497782da 239f282547e68e1a6527fc87 25c3311b72ae7def0e7fb36f 25e47a408e6ebacb82ce287b 25fdd8e4a2a9bd8f26a45d76
2757f1ce858674e037490b68 276b523ecfd81baa477bd176 28712e59bb284856a7178e78 29edd3d106fecf1a9ef05189 29fa6f8f911930faa484cc7e
2abb166b96ee036922bc97ed 2d48a370dbf92ddcb32f1e37 2f732a2551f58e4a9dac792b 31090cd37dbd6f364563bf57 32bb6d45002be75de71310f6
33ac87867ed8752b362148a7 34b1f3ee3579cc139b6b9559 35525c19843f0c91054d3a91 3799a00a12d5a95f33e5da54 3a17f43c70af80bf3525f798
3ab0876e20618302a11ce179 3af9202562508da40f254b47 3b1a2baad18e565004d9c205 3b412ca85db4ba87a9237aa3 3bf810c87e17bcd3d2312e1d
3c193232e860b7077c5ea6aa 3c5a4b473a7d403f16973c0a 3e8815bd5bbcf96ea83ff8fd 3fac315895c3799d1d9846a5 411d66cc7624392e42fd8ea4
4225e8044d98cb8328a236e9 426e7b4020cc003dde9daa55 442187ae1972b6c10e69af0a 452ca7a3bdb1fb62f99e0448 46810b7375f4391f3d269acc
47f8d9362cd875d04bdf06bf 4acb12ff2aa9211aa110f579 50dea62f2b402f042062c205 52b1e14f0c06855ad318bee7 52b3092bb02f13c296bd8a75
52f16560e02956c925c43cf7 5517462577031a9cc612724b 564562bda14d7ae2db20398a 57dd9b079afd0b198abdeb4b 589512d421ee7bd4877a6851
5976b15fe2d98507548d2b29 5bb7e3b80f8232ad77da18ad 5c8a631e654106302cb1e7af 5de1b9679fb0711336f55877 5df915ed08f51edcfbdd5790
5e71213fc43533f14e431b48 5ef4539381519b56756ed570 63a857c41e913fcfeffabbc8 6445152a4bed4f8b1e56d1ef 6463f7cff666a99939cd6cd2
64e1f22010559c777f2a59a7 6631718b912ad42958ba2d60 69338ddc8ea995af9f19fafd 69cccfff3a7d70f7ccd9bb4e 6abe6f70f1871817dfa3f47f
6f659f94e8ad9507662686cc 71843a4015bb79771d23ef87 71a36d1ee93b834c820a3f44 71cbd9aa966223efd012e946 725bc690e00a3670025860c5
75cc40ffa93eb2867c1c01e8 7677d45b6af06e83cd6531c1 793702e312b3a4de2c4bb7bd 79a19e1c80cd2425d75783e7 7b84556358c3815c49360c5c
7cba10c7465a1141357a7a7e 7cc7579b998a78f43c585159 7dae8af7668aa5e3477018db 7df562a90117d9181ded1ce0 7f30482f8a3a881c97e6e8fe
8000a4e00c126af569fb0053 81063beb1a9bec0a8bf75cad 823cb8ab4b23974fb36d89b2 82a120065dac5480a39b9d57 8332255a3e3585a147bb0eda
836029e64b8ae15299c33de9 8393deb749a801b07d4a3854 8394acbfb1f1838cda8882cf 85341c87f38300ca264d6a37 85995d84bf51bddf182138b0
8688810682c01f778fa0e5f5 87ae2b68c501b35153ba0208 88ef6b9c42f6e8ac1dc20de8 8957bc51045e4f3d64fe332b 8c7290c849edd4936dd1a97c
8ed8e789ab2e22ac5bddcfa1 8efb810636c6cbff7b29c93c 91542ca252b10ba2657b46db 93b5f6e69d38c60c71100a46 943d7ae8b46293bf4a74aaca
962106f4dda4f9816c8a287b 98680691b384684e554c5bfb 991000276308bdc0fadd1f95 a26b825c414eb43aa2aaad65 a3d8b1fa791e59081b0a03c0
a633f321e86fe521bd6496cc a96222849cc3ee01f059243b a9dced08d7ade13e126d2a56 a9efc8c6f4b8f9fa24ed36e4 abc6548b8210970a034a9703
abe7b95f64ef34401dda1d78 adca3e2f42a6116e67bda2b8 ae0222c87c45b0f62d7a3b6c aeed227545c60fd63760ab50 b352ca2f0a882b7dad9c8907
b4bad260b73aa8e6a1ca9ad7 b5f793c89ac0db44db430c1f b6131c74dc73e4dccb40a042 b62490b0820a6a8ef02997a0 b7c4ac665243d041c46c8a54
ba1a62b4d67791af75353dac baf873d698f782aabbe76b37 bb836c2f0e0635c50155fbba bd3e9178969346ab816a5e50 c37974b6b87a2ac5295d3dc4
c400369fe2c1bbbc68933b47 c40e7ca385d25f738f9a2117 c4c3d9cfe85558dc44b08e7c c597924d6afff668111aaca2 c64b5cb5d500a0b108bf65d2
c76eb06b51bd2a446fb20a39 ca6bbddf95d814d1108d15f6 cade1a475902866072a94fc1 cc2921b115ec8655be5c7833 ccce11a9b33b3bffe4f22640
ce019dd361f1e6fe0f1ecb8a d0b53b22f96d38180957d0ad d2212bc10e82d1bc1df98174 d24c5907ef47b21c9fa34e50 d59ffb2f82d2bdf74cb4bb25
d5d8c1b5998956118ba1fd8c d64782ea5802a1fc4b304f9c d7abb4b978deea29c761e435 d8255ac5ea1dcd42a5d52968 d84d0b2b7dd3febfc0316ae5
da52bcf66b5952e132079bd9 da7a8396b45212f2ae1e487c dabe2ed424f50b0a92d6128a dd560093f183b28da36deb7e ddef356294ab5a5df892b24f
df53ce8f2bc6782cfb6d24fd df5ae335a0dc32a9d32659ff dfc710e88120cca692a2d177 dfd289771530c2d7cccd39b2 e02d04f24e97ed320ad1b1c8
e2a33c7dcb650f152d6eb723 e510488e3d875699c8788b73 e76448eff642c9f9f21bfb0c e80a8bd4dae885d477427945 e8beade730d5c7b815323bb2
e9c8dd955300fd02aec670ca eae9834fcccd732cb12cf107 ee41ddc473d51a3f25e00688 ee721f38605a12f0e184f940 eef12f3179be8962e619f177
ef54db7f085c430749bec7bb f026e58212613511876589ab f0605f369565ed232a5d6013 f18f0fd039ad38c6233d4a11 f1ad28ef9a241fe2a352ee8d
f37025929894ae4610399697 f3f7a1ba46568c56c182d4d4 f6921be935b5a3e7950af6e0 f7e82aa7be21972a9a9b6ba3 f9eadade4fc8effab252dfd0
f9fbe40cb1bbc7714bb5dadf fbdd8a07cc7d309f6e6204fa fcc63ba0f791d9ed4753f3c5 ff8a11cb48552111e4d61956 ffaaae175e03709d86e72a7e""".split()
CAT = {  # id prefix -> (catalyst_type, quote); every other item is "none"
 "10a4a699": ("offering", "Raises $325,000"),
 "123bceed": ("regulatory", "Receives FDA Complete Response Letter"),
 "140110ea": ("offering", "Registered Direct Offering"),
 "1a9fd59d": ("clinical", "Reports Updated Data from BEACON Phase 1/2 Trial"),
 "226f4522": ("contract", "Strategic Collaboration with Sobi"),
 "2757f1ce": ("clinical", "Presents Phase 1 Data for CITY-FXI"),
 "33ac8786": ("clinical", "Reports Positive Topline Results from Pivotal Study"),
 "3b412ca8": ("merger", "Scarborough Company Acquired by Jeremy Hans"),
 "3e8815bd": ("clinical", "Enrollment Update for PATHFINDER Clinical Trial"),
 "52b3092b": ("offering", "Full Exercise of Underwriters' Option to Purchase Additional Shares"),
 "5c8a631e": ("regulatory", "Regional Water Board's Approval"),
 "6445152a": ("regulatory", "Receive U.S. Food and Drug Administration Approval"),
 "7677d45b": ("clinical", "Presents Updated Positive Phase 2 RALLY-MF Data"),
 "79a19e1c": ("earnings", "Announces Fiscal 2027 First Quarter Results"),
 "7dae8af7": ("earnings", "Expects FY2026 Revenue of At Least $28.5 Million"),
 "7f30482f": ("merger", "Closes Acquisition of Ausgold"),
 "86888106": ("merger", "Closes Acquisition of Ausgold"),
 "823cb8ab": ("regulatory", "SELECTED AS A STRATEGIC PROJECT UNDER THE EUROPEAN UNION'S CRITICAL RAW MATERIALS ACT"),
 "85341c87": ("contract", "Partners with Doctor's Data"),
 "85995d84": ("merger", "Following Combination of Two Established Regional Internet Providers"),
 "8c7290c8": ("clinical", "89% progression free survival and 91% overall survival benefit"),
 "8ed8e789": ("clinical", "Standard Chemoimmunotherapy for Relapsed/Refractory Diffuse Large B-Cell Lymphoma in Phase 3 Trial"),
 "a3d8b1fa": ("merger", "Obtaining Fair Deals for their Shareholders"),
 "b6131c74": ("offering", "$5 Million Private Placement"),
 "baf873d6": ("contract", "Engaged to Provide Independent Design Review Service"),
 "bd3e9178": ("offering", "Raises Multimillion-Dollar Seed Round"),
 "d8255ac5": ("merger", "APPROVES SPIN-OFF OF AXIOM"),
 "d84d0b2b": ("clinical", "Presents New Research to Advance Castleman Disease Diagnosis"),
 "eae9834f": ("clinical", "Data Reinforcing Durable Outcomes in Earlier-Line Multiple Myeloma"),
 "ee41ddc4": ("clinical", "Present Two Breast Cancer Studies at SABCS 2026"),
 "f0605f36": ("clinical", "Ziftomenib as a Potential Cornerstone of Combination Therapy in AML at ASH 2026"),
 "f3702592": ("clinical", "Announces Updated Clinical Results for Bezuclastinib"),
 "f3f7a1ba": ("offering", "Flow-Through Unit Private Placement"),
 "f9eadade": ("clinical", "Announces Updated Clinical Data of ISB 2001"),
 "fbdd8a07": ("merger", "schließt den Verkauf seiner Anteile an Essendi ab"),
 "ff8a11cb": ("clinical", "aktualisierte klinische Daten zu ISB 2001"),
}
DIL = {"140110ea": "Registered Direct Offering", "52b3092b": "Option to Purchase Additional Shares",
       "b6131c74": "Private Placement", "f3f7a1ba": "Flow-Through Unit Private Placement"}
RS = {"25e47a40": "Authorize Potential Share Consolidation"}
assert len(IDS) == 200 and len(set(IDS)) == 200, len(IDS)
for d in (CAT, DIL, RS):
    for p in d: assert sum(i.startswith(p) for i in IDS) == 1, p
out = {}
for i in IDS:
    c = next((v for p, v in CAT.items() if i.startswith(p)), ("none", ""))
    dq = next((v for p, v in DIL.items() if i.startswith(p)), "")
    rq = next((v for p, v in RS.items() if i.startswith(p)), "")
    out[i] = {"catalyst_type": {"value": c[0], "quote": c[1]},
              "dilution_words": {"value": "yes" if dq else "no", "quote": dq},
              "going_concern_words": {"value": "no", "quote": ""},
              "reverse_split_words": {"value": "yes" if rq else "no", "quote": rq}}
body = json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False).encode()
open("/home/claude/models/bakeoff/new200_labels.json", "wb").write(body)
open("/home/claude/models/bakeoff/new200_labels.sha256", "w").write(hashlib.sha256(body).hexdigest() + "\n")
print(hashlib.sha256(body).hexdigest(), len(body))
