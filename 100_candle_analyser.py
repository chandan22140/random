import time
import os
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
import pandas as pd
import telebot
from selenium.common.exceptions import (
    TimeoutException,
    UnexpectedAlertPresentException,
    NoAlertPresentException,
    StaleElementReferenceException,
    ElementClickInterceptedException,
)
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
from datetime import date
import requests
 
# Returns the current local date
today = date.today()
def csv_to_pdf(csv_file, pdf_file):
    # Read the CSV file into a DataFrame
    df = pd.read_csv(csv_file)
    
    # Create a PDF document
    pdf = SimpleDocTemplate(pdf_file, pagesize=letter)
    elements = []
    
    # Convert DataFrame to a list of lists
    data = [df.columns.to_list()] + df.values.tolist()
    
    # Create a table with the data
    table = Table(data)
    
    # Add style to the table
    style = TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ])
    
    table.setStyle(style)
    
    # Add the table to the elements list
    elements.append(table)
    
    # Build the PDF
    pdf.build(elements)

    return pdf_file


API_KEY = "6578694344:AAGKwvfmwOK5FTG5ue3PJHVbHf3LWLsMtuY"
bot1 = telebot.TeleBot(API_KEY, parse_mode=None)


def dismiss_alert_if_present(active_driver):
    try:
        alert = active_driver.switch_to.alert
        _ = alert.text
        alert.dismiss()
        return True
    except NoAlertPresentException:
        return False


def safe_send_message(chat_id, text):
    try:
        bot1.send_message(chat_id, text)
    except requests.exceptions.RequestException as exc:
        print(f"Telegram send_message failed: {exc}")
    except Exception as exc:
        print(f"Telegram send_message failed: {exc}")


def kill_driver(d):
    try:
        if getattr(d, "service", None) and getattr(d.service, "process", None):
            d.service.process.kill()
    except Exception:
        pass
    try:
        d.quit()
    except Exception:
        pass


def create_driver():
    chrome_options = webdriver.ChromeOptions()
    chrome_options.page_load_strategy = "eager"
    chrome_options.add_argument("--disable-notifications")
    chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.set_capability("unhandledPromptBehavior", "accept")
    chrome_options.add_experimental_option(
        "prefs",
        {
            "profile.default_content_setting_values.notifications": 2,
            "profile.managed_default_content_settings.images": 2,
        },
    )
    d = webdriver.Chrome(options=chrome_options)
    d.set_page_load_timeout(20)
    d.set_script_timeout(20)
    try:
        d.command_executor._client_config.timeout = 30
    except Exception:
        pass
    return d


driver = create_driver()

# List of stock symbols and names (replace this with the actual list you have)
# stocks = ['aclbsl', 'adbl', 'ahl', 'ahpc', 'akjcl', 'akpl', 'albsl', 'alicl', 'anlb', 'api', 'avyan', 'barun', 'bbc', 'bedc', 'bfc', 'bgwt', 'bhdc', 'bhl', 'bhpl', 'bnhc', 'bnl', 'bnt', 'bpcl', 'cbbl', 'cfcl', 'cgh', 'chcl', 'chdc', 'chl', 'cit', 'city', 'ckhl', 'cli', 'corbl', 'cycl', 'czbil', 'ddbl', 'dhpl', 'dlbs', 'dolti', 'dordi', 'ebl', 'edbl', 'ehpl', 'enl', 'fmdbl', 'fowad', 'gbbl', 'gbime', 'gblbs', 'gcil', 'gfcl', 'ghl', 'gilb', 'glbsl', 'glh', 'gmfbs', 'gmfil', 'grdbl', 'gufl', 'gvl', 'hathy', 'hbl', 'hdhpc', 'hdl', 'hei', 'hhl', 'hidcl', 'hlbsl', 'hli', 'hppl', 'hrl', 'hurja', 'icfc', 'igi', 'ihl', 'ilbs', 'ili', 'jalpa', 'jbbl', 'jblb', 'jfl', 'joshi', 'jslbb', 'kbl', 'kbsh', 'kdl', 'kkhc', 'klbsl', 'kmcdb', 'kpcl', 'krbl', 'ksbbl', 'lbbl', 'lec', 'licn', 'llbs', 'lsl', 'luk', 'makar', 'mandu', 'mbjc', 'mbl', 'mchl', 'mdb', 'mehl', 'mel', 'men', 'mero', 'mfil', 'mhcl', 'mhl', 'mhnl', 'mkcl', 'mkhc', 'mkhl', 'mkjc', 'mlbbl', 'mlbl', 'mlbs', 'mlbsl', 'mmkjl', 'mnbbl', 'mpfl', 'mshl', 'mslb', 'nabbc', 'nabil', 'nadep', 'nbl', 'nesdo', 'nfs', 'ngpl', 'nhdl', 'nhpc', 'nica', 'nicl', 'niclbsl', 'nifra', 'nil', 'nimb', 'nlg', 'nlic', 'nlicl', 'nmb', 'nmbmf', 'nmfbs', 'nmlbbl', 'nric', 'nrm', 'nrn', 'ntc', 'nubl', 'nyadi', 'ohl', 'pcbl', 'pfl', 'phcl', 'pmhpl', 'pmli', 'ppcl', 'ppl', 'prin', 'profl', 'prvu', 'radhi', 'rawa', 'rbcl', 'rfpl', 'rhgcl', 'rhpl', 'ridi', 'rlfl', 'rnli', 'rsdc', 'ruru', 'sabsl', 'sadbl', 'sahas', 'salico', 'samaj', 'sanima', 'sapdbl', 'sarbtm', 'sbi', 'sbl', 'scb', 'sdlbsl', 'sfcl', 'sghc', 'sgic', 'shel', 'shine', 'shivm', 'shl', 'shlb', 'shpc', 'sicl', 'sifc', 'sigs2', 'sigs3', 'sikles', 'sindu', 'sjcl', 'sjlic', 'skbbl', 'slbbl', 'slbsl', 'smata', 'smb', 'smfbs', 'smh', 'smhl', 'smjc', 'snli', 'sona', 'spc', 'spdl', 'sphl', 'spil', 'spl' , 'srli', 'sshl', 'stc', 'swbbl', 'swmf', 'tamor', 'tpc', 'trh', 'tshl', 'tvcl', 'uail', 'uhewa', 'ulbsl', 'ulhc', 'umhl', 'umrh', 'unhpl', 'unl', 'unlb', 'upcl', 'upper', 'ushec', 'ushl', 'uslb', 'vlbs', 'vlucl', 'wnlb']
# stocks = ['NABIL', 'NIMB', 'SCB', 'HBL', 'SBI', 'NBB', 'EBL', 'BOKL', 'NICA', 'MBL', 'LSL', 'KBL', 'LUBL', 'NCCB', 'SBL', 'YHL', 'SHL', 'TRH', 'OHL', 'ESC', 'NFD', 'NHPC', 'BPCL', 'CHCL', 'STC', 'BBC', 'NBCK', 'NTL', 'NWC', 'NIDC', 'NDB', 'GRAND', 'NUBL', 'CBBL', 'PDBL', 'DDBL', 'GDBL1', 'BUDBL', 'SDBL', 'BBBL', 'SANIMA', 'NABBC', 'BBBLN', 'SBBLJ', 'GDBNL', 'NICL', 'RBCL', 'NLICL', 'HEI', 'UAIL', 'EIC', 'SPIL', 'NIL', 'PRIN', 'SALICO', 'IGI', 'NLIC', 'LICN', 'PICL', 'LGIL', 'SICL', 'MSM', 'NFS', 'BNL', 'NCM', 'BJM', 'NLO', 'NNFC', 'NSM', 'NVG', 'KBBL', 'RJM', 'GUFL', 'BSM', 'PFCL', 'GRU', 'UFCL', 'JSM', 'CIT', 'AVU', 'NABB', 'BNT', 'NFL', 'HBT', 'ACEDBL', 'BSL', 'YFL', 'UNL', 'GFLK', 'SFC', 'NKU', 'UFLK', 'HTL', 'NHMF', 'SBPP', 'BFC', 'FHL', 'MFL', 'SRS', 'LFC', 'GFCL', 'NBBU', 'PFC', 'HDL', 'PFL', 'LFLC', 'NMB', 'SFL', 'AEFL', 'NBFL', 'UFL', 'ILFC', 'SIFC', 'CFCL', 'NSLMB', 'PFCLL', 'NDFL', 'SYFL', 'JFL', 'STFL', 'OFL', 'CMBF', 'FFCL', 'PRVU', 'SFCL', 'BJFL', 'EFL', 'CMB', 'PFIL', 'SFFIL', 'APEX', 'GMFIL', 'IMEFI', 'BFIL', 'PFLBS', 'SUPRME', 'SWBBL', 'NCMMF', 'IFIL', 'SODBL', 'CMBSL', 'ICFC', 'EDBL', 'MLBL1', 'EBLCP', 'NEFL', 'BLDBL', 'SIL', 'IDBL', 'CEFL', 'NTC', 'PRBBL', 'DBBL', 'LBFIL', 'SAFL', 'SUBBL', 'KAFIL', 'CEDBL', 'TBBL', 'PROFL', 'PGBL', 'GBIME', 'REDBL', 'AXIS', 'SBSL', 'CZBIL', 'BOAN', 'AFL', 'PCBL', 'LBBL', 'SRBL', 'AHPC', 'CFL', 'MGBL', 'PDB', 'MBBL', 'MDB', 'PBSL', 'RBSL', 'ALICL', 'KDBL', 'SEWA', 'HLI', 'NGBL', 'NMLBBL', 'ADBL', 'ODBL', 'MLBL', 'SJLIC', 'UBBL', 'ALDBL', 'SDFL', 'ZFL', 'SMF', 'SLFL', 'GSDBL', 'UFIL', 'PRDBL', 'SETI', 'GBBL', 'JBBL', 'KNBL', 'GDBL', 'HATH', 'KEBL', 'KRBL', 'HFL', 'TNBL', 'ARDBL', 'VFL', 'WDBL', 'PRBL', 'GLICL', 'CNDBL', 'CORBL', 'PURBL', 'KSBBL', 'RARA', 'HAMA', 'MPFL', 'SADBL', 'SHINE', 'MNBBL', 'BHBL', 'BGDBL', 'FMDBL', 'JBNL', 'SMFDB', 'TDBL', 'GULMI', 'KADBL', 'NCDBL', 'PADBL', 'METRO', 'RDBL', 'MFIL', 'NBL', 'SIGS1', 'INDB', 'KKBL', 'CBL', 'CIVIC', 'BRTBL', 'INDBL', 'KHDBL', 'NBF1', 'CTBNL', 'SLBBL', 'NLG', 'SINDU', 'MEGA', 'JHBL', 'MIDBL', 'NBSL', 'GABL', 'SKBBL', 'RMDC', 'HAMRO', 'JEFL', 'GBLBS', 'RLFL', 'MSBBL', 'SHPC', 'NSLB', 'KMCDB', 'MTBL', 'NCDB', 'CSDBL', 'MLBBL', 'NBBL', 'CCBL', 'TRHPR', 'RIDI', 'MMDBL', 'SEOS', 'EKBL', 'LLBS', 'SHBL', 'KCDBL', 'NMBSF1', 'NIBSF1', 'LVF1', 'RBBBL', 'BFCL', 'MMFDB', 'BARUN', 'VLBS', 'MSMBS', 'SBLD78', 'HLBSL', 'MATRI', 'JSLBB', 'API', 'NMBMF', 'GILB', 'SWMF', 'SKDBL', 'SAJHA', 'GIMES1', 'MERO', 'HIDCL', 'NGPL', 'GRDBL', 'NMFBS', 'RSDC', 'SLBS', 'KKHC', 'NMBHF1', 'NEF', 'DHPL', 'NIBLPF', 'AKPL', 'FOWAD', 'SPDL', 'UMHL', 'SMATA', 'SDESI', 'LEMF', 'CHL', 'HPPL', 'MSLB', 'NHDL', 'SEF', 'SMB', 'SAEF', 'USLB', 'RADHI', 'AMFI', 'NICGF', 'CMF1', 'WNLB', 'RRHP', 'NADEP', 'PMHPL', 'KPCL', 'AKJCL', 'JOSHI', 'ACLBSL', 'UPPER', 'SLBSL', 'GHL', 'ALBSL', 'SHIVM', 'UPCL', 'MHNL', 'SPARS', 'PPCL', 'GMFBS', 'NAGRO', 'HURJA', 'NICAD85/86', 'GLBSL', 'SAND2085', 'SMFBS', 'UNHPL', 'ILBS', 'SRD80', 'NBF2', 'GBD80/81', 'RHPL', 'SJCL', 'SABSL', 'AKBSL', 'NMBD2085', 'NIBD2082', 'GGBSL', 'NBBD2085', 'TMDBL', 'SIGS2', 'SAPDBL', 'CMF2', 'NICBF', 'SBLD83', 'MBLD2085', 'NMB50', 'NICD83/84', 'NICAD8283', 'BOKD2079', 'EBLD2078', 'SBLD2082', 'HBLD83', 'PBLD86', 'SFMF', 'SRBLD83', 'LBLD86', 'HDHPC', 'NRIC', 'ICFCD83', 'GWFD83', 'KBLD86', 'ADBLD83', 'NICLBSL', 'CIZBD86', 'SBIBD86', 'NBLD82', 'AIL', 'NICAD8182', 'SMPDA', 'NRN', 'RLI', 'LUK', 'LEC', 'PBLD84', 'GIC', 'SSHL', 'SGIC', 'SBLD84', 'MEN', 'UMRH', 'PMLI', 'CGH', 'NIFRA', 'SBD87', 'SLCF', 'GLH', 'MLBSL', 'JLI', 'NIBD84', 'MFLD85', 'KEF', 'SHEL', 'RURU', 'NCCD86', 'SBCF', 'CHDC', 'PSF', 'KSBBLD87', 'NIBSF2', 'JBLB', 'MKLB', 'ULI', 'NBLD87', 'ADBLB', 'BOKD86', 'PBLD87', 'NMBD87/88', 'NMBEB92/93', 'SAMAJ', 'NICSF', 'RMF1', 'MND84/85', 'SRLI', 'LBLD88', 'PBD85', 'SDBD87', 'MBLD87', 'NICD88', 'RBBD83', 'GBILD86/87', 'MKJC', 'MLBS', 'JBBD87', 'SAHAS', 'TPC', 'MMF1', 'NBF3', 'SPC', 'NYADI', 'NBLD85', 'ADBLB86', 'ADBLB87', 'MBJC', 'BNHC', 'GBBD85', 'ENL', 'RULB', 'JALPA', 'NESDO', 'CBLD88', 'EBLD86', 'GVL', 'BHL', 'ULBSL', 'CYCL', 'RFPL', 'CCBD88', 'DORDI', 'ADLB', 'NICFC', 'KDBY', 'BHDC', 'HHL', 'PBD88', 'SBLD89', 'UHEWA', 'SGHC', 'MHL', 'USHEC', 'NMBUR93/94', 'GIBF1', 'RHGCL', 'SBD89', 'SBID83', 'PBD84', 'AVYAN', 'EBLD85', 'SPHL', 'PPL', 'DLBS', 'NSIF2', 'SIKLES', 'KBLD89', 'KLBS', 'EHPL', 'SHLB', 'PHCL', 'BHPL', 'BOKD86KA', 'HBLD86', 'NIBLGF', 'SAGF', 'UNLB', 'NIFRAUR85/86', 'SMHL', 'SPL', 'SMH', 'MKHC', 'AHL', 'KDL', 'EBLEB89', 'SFEF', 'TAMOR', 'MHCL', 'SMJC', 'ANLB', 'BPW', 'MAKAR', 'MKHL', 'GBILD84/85', 'DOLTI', 'BEDC', 'CITY', 'PRSF', 'MCHL', 'IHL', 'SCBD', 'RMF2', 'MEL', 'NMBD89/90', 'RAWA', 'SIGS3', 'NRM', 'ILI', 'C30MF', 'USHL', 'GCIL', 'TSHL', 'MLBLD89', 'KBSH', 'LBBLD89', 'LVF2', 'RNLI', 'SNLI', 'MEHL', 'ULHC', 'CLI', 'SBID89', 'MANDU', 'HATHY', 'BGWT', 'MSHL', 'SONA', 'MMKJL', 'TVCL', 'KBLD90', 'H8020', 'VLUCL', 'MKCL', 'CIZBD90', 'CKHL', 'NWCL', 'HRL', 'NICGF2', 'NABILD87', 'KSY', 'SARBTM', 'NIMBD90', 'NIBLSTF', 'MNMF1', 'GMLI', 'GSY', 'ICFCD88', 'NMIC', 'CREST', 'NMBHF2', 'EBLD91', 'OMPL', 'MBLEF', 'PURE', 'RSY', 'NIFRAGED', 'TTL', 'SANVI', 'RBBD2088', 'NICAD2091', 'BHCL', 'GBIMESY2', 'HIMSTAR', 'SBLD2091', 'SHINED', 'MABEL', 'SBID2090', 'HLICF', 'DHEL', 'SAGAR', 'SWASTIK', 'BUNGAL', 'BANDIPUR', 'NABILD2089', 'JHAPA', 'SAIL', 'RBBF40', 'SYPNL', 'CSY', 'SABBL', 'RSML', 'HFIN', 'SOHL', 'NSY', 'BJHL', 'SKHL', 'RLEL', 'SKHEL', 'NABILPNP', 'ICFCD89', 'KSBBLPNP', 'SIPD', 'PCIL', 'SBLPNP', 'SANIMAPNP', 'KHPL']
# stocks = ['NICAD85/86', 'GLBSL', 'SAND2085', 'SMFBS', 'UNHPL', 'ILBS', 'SRD80', 'NBF2', 'GBD80/81', 'RHPL', 'SJCL', 'SABSL', 'AKBSL', 'NMBD2085', 'NIBD2082', 'GGBSL', 'NBBD2085', 'TMDBL', 'SIGS2', 'SAPDBL', 'CMF2', 'NICBF', 'SBLD83', 'MBLD2085', 'NMB50', 'NICD83/84', 'NICAD8283', 'BOKD2079', 'EBLD2078', 'SBLD2082', 'HBLD83', 'PBLD86', 'SFMF', 'SRBLD83', 'LBLD86', 'HDHPC', 'NRIC', 'ICFCD83', 'GWFD83', 'KBLD86', 'ADBLD83', 'NICLBSL', 'CIZBD86', 'SBIBD86', 'NBLD82', 'AIL', 'NICAD8182', 'SMPDA', 'NRN', 'RLI', 'LUK', 'LEC', 'PBLD84', 'GIC', 'SSHL', 'SGIC', 'SBLD84', 'MEN', 'UMRH', 'PMLI', 'CGH', 'NIFRA', 'SBD87', 'SLCF', 'GLH', 'MLBSL', 'JLI', 'NIBD84', 'MFLD85', 'KEF', 'SHEL', 'RURU', 'NCCD86', 'SBCF', 'CHDC', 'PSF', 'KSBBLD87', 'NIBSF2', 'JBLB', 'MKLB', 'ULI', 'NBLD87', 'ADBLB', 'BOKD86', 'PBLD87', 'NMBD87/88', 'NMBEB92/93', 'SAMAJ', 'NICSF', 'RMF1', 'MND84/85', 'SRLI', 'LBLD88', 'PBD85', 'SDBD87', 'MBLD87', 'NICD88', 'RBBD83', 'GBILD86/87', 'MKJC', 'MLBS', 'JBBD87', 'SAHAS', 'TPC', 'MMF1', 'NBF3', 'SPC', 'NYADI', 'NBLD85', 'ADBLB86', 'ADBLB87', 'MBJC', 'BNHC', 'GBBD85', 'ENL', 'RULB', 'JALPA', 'NESDO', 'CBLD88', 'EBLD86', 'GVL', 'BHL', 'ULBSL', 'CYCL', 'RFPL', 'CCBD88', 'DORDI', 'ADLB', 'NICFC', 'KDBY', 'BHDC', 'HHL', 'PBD88', 'SBLD89', 'UHEWA', 'SGHC', 'MHL', 'USHEC', 'NMBUR93/94', 'GIBF1', 'RHGCL', 'SBD89', 'SBID83', 'PBD84', 'AVYAN', 'EBLD85', 'SPHL', 'PPL', 'DLBS', 'NSIF2', 'SIKLES', 'KBLD89', 'KLBS', 'EHPL', 'SHLB', 'PHCL', 'BHPL', 'BOKD86KA', 'HBLD86', 'NIBLGF', 'SAGF', 'UNLB', 'NIFRAUR85/86', 'SMHL', 'SPL', 'SMH', 'MKHC', 'AHL', 'KDL', 'EBLEB89', 'SFEF', 'TAMOR', 'MHCL', 'SMJC', 'ANLB', 'BPW', 'MAKAR', 'MKHL', 'GBILD84/85', 'DOLTI', 'BEDC', 'CITY', 'PRSF', 'MCHL', 'IHL', 'SCBD', 'RMF2', 'MEL', 'NMBD89/90', 'RAWA', 'SIGS3', 'NRM', 'ILI', 'C30MF', 'USHL', 'GCIL', 'TSHL', 'MLBLD89', 'KBSH', 'LBBLD89', 'LVF2', 'RNLI', 'SNLI', 'MEHL', 'ULHC', 'CLI', 'SBID89', 'MANDU', 'HATHY', 'BGWT', 'MSHL', 'SONA', 'MMKJL', 'TVCL', 'KBLD90', 'H8020', 'VLUCL', 'MKCL', 'CIZBD90', 'CKHL', 'NWCL', 'HRL', 'NICGF2', 'NABILD87', 'KSY', 'SARBTM', 'NIMBD90', 'NIBLSTF', 'MNMF1', 'GMLI', 'GSY', 'ICFCD88', 'NMIC', 'CREST', 'NMBHF2', 'EBLD91', 'OMPL', 'MBLEF', 'PURE', 'RSY', 'NIFRAGED', 'TTL', 'SANVI', 'RBBD2088', 'NICAD2091', 'BHCL', 'GBIMESY2', 'HIMSTAR', 'SBLD2091', 'SHINED', 'MABEL', 'SBID2090', 'HLICF', 'DHEL', 'SAGAR', 'SWASTIK', 'BUNGAL', 'BANDIPUR', 'NABILD2089', 'JHAPA', 'SAIL', 'RBBF40', 'SYPNL', 'CSY', 'SABBL', 'RSML', 'HFIN', 'SOHL', 'NSY', 'BJHL', 'SKHL', 'RLEL', 'SKHEL', 'NABILPNP', 'ICFCD89', 'KSBBLPNP', 'SIPD', 'PCIL', 'SBLPNP', 'SANIMAPNP', 'KHPL']
import json

# Load stocks list from csvs/symbol_names.json if present, else expect a hardcoded `stocks` variable
try:
    from pathlib import Path
    symbols_file = Path(__file__).resolve().parent / 'csvs' / 'symbol_names.json'
    if symbols_file.exists():
        with symbols_file.open('r', encoding='utf-8') as sf:
            loaded = json.load(sf)
            if isinstance(loaded, dict) and loaded:
                stocks = list(loaded.keys())
                print(f"Loaded {len(stocks)} stocks from {symbols_file}")
            elif isinstance(loaded, list) and loaded:
                stocks = loaded
                print(f"Loaded {len(stocks)} stocks from {symbols_file}")
except Exception as e:
    print(f"Could not load symbol_names.json: {e}")

# in merger ['klbsl', 'jalpa', 'sabsl', 'sdlbsl']
# remove_list = (['adlb', 'ail', 'akbsl', 'amfi', 'bhbl', 'bokl', 'bpw', 'cbl', 'cefl', 'dbbl', 'eblcp', 'eic', 'gdbl', 'gic', 'gimes1', 'glicl', 'hamro', 'hath', 'hgi', 'jbnl', 'jefl', 'jli', 'kadbl', 'kebl', 'klbs', 'kmfl', 'knbl', 'lbl', 'lfc', 'lgil', 'mega', 'mmfdb', 'msmbs', 'nabilp', 'nagro', 'nbb', 'nbbl', 'nccb', 'ncdb', 'nib', 'nidc', 'nlbbl', 'nlo', 'nnlb', 'nslb', 'odbl', 'pic', 'picl', 'plic', 'purbl', 'rbs', 'rli', 'rmdc', 'rrhp', 'rulb', 'sbblj', 'sdesi', 'seos', 'sffil', 'sgi', 'shbl', 'sic', 'sil', 'slbs', 'sli', 'slicl', 'smfdb', 'spars', 'srbl', 'srs', 'syfl', 'tmdbl', 'ufl', 'uic', 'uli'])

# stocks = [i for i in stocks if i not in remove_list]
# stocks = sorted(stocks)

wait_time = 1.5
# Base URL for the stock detail page
base_url = 'https://merolagani.com/CompanyDetail.aspx?symbol='
# Function to extract table data
def extract_table_data(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')

    # Find the table inside the price history container
    div = soup.find('div', {'id': 'ctl00_ContentPlaceHolder1_CompanyDetail1_divDataPrice'})
    table = div.find('table') if div else soup.find('table', {'class': 'table table-bordered table-striped table-hover'})
    
    # Check if table exists
    if not table:
        print("Table not found")
        return []

    # Initialize a list to store the table data
    data = []

    # Process the table rows
    rows = table.find_all('tr')
    for row in rows:
        cells = row.find_all('td')
        if not cells:
            continue

        cells_text = []
        for cell in cells:
            entry = cell.get_text(strip=True) 
            if "/" not in entry:
                try:
                    cells_text.append(float(entry.replace(",", "")))
                except ValueError:
                    cells_text.append(None)
            else:
                cells_text.append(entry)

        # Ensure valid row with expected length and valid date in column index 1
        if len(cells_text) >= 9 and cells_text[1] and "/" in str(cells_text[1]):
            data.append(cells_text[:9])

    return data


skipped_list = []
dead_list = []


current_idx = int(os.environ.get("START_INDEX", "0"))


def readWebpages(start_from=0):
    global driver, current_idx
    skip_if_date = os.environ.get("SKIP_IF_LATEST_DATE", "").strip()
    for idx, symbol in enumerate(stocks):
        if idx < start_from:
            continue
        current_idx = idx
        if skip_if_date:
            csv_check = f'csvs/{symbol.replace("/", "_")}_table_data.csv'
            if os.path.exists(csv_check):
                try:
                    existing_dates = pd.read_csv(csv_check, usecols=["Date"])["Date"].dropna()
                    if not existing_dates.empty and str(existing_dates.iloc[0]).strip() >= skip_if_date:
                        continue
                except Exception:
                    pass

        print(f"[{idx+1}/{len(stocks)}] Processing {symbol}", flush=True)

        # Navigate to the stock detail page with retry & driver recovery
        loaded = False
        for attempt in range(2):
            try:
                driver.get(base_url + symbol)
                dismiss_alert_if_present(driver)
                loaded = True
                break
            except Exception as exc:
                print(f"Navigation error for {symbol} (attempt {attempt + 1}): {exc}", flush=True)
                kill_driver(driver)
                driver = create_driver()
        if not loaded:
            print(f"Skipping {symbol} due to repeated navigation errors.", flush=True)
            skipped_list.append(symbol)
            continue

        # Wait for the "Price History" tab to load and be clickable
        history_tab_xpath = "//a[@id='ctl00_ContentPlaceHolder1_CompanyDetail1_lnkHistoryTab']"
        try:
            history_tab = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.XPATH, history_tab_xpath))
            )
        except UnexpectedAlertPresentException:
            dismiss_alert_if_present(driver)
            history_tab = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.XPATH, history_tab_xpath))
            )
        except TimeoutException:
            print(f"Timeout while waiting for history tab for {symbol}")
            continue
        
        # Click on the "Price History" tab
        try:
            history_tab.click()
        except StaleElementReferenceException:
            history_tab = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.XPATH, history_tab_xpath))
            )
            history_tab.click()
        except UnexpectedAlertPresentException:
            dismiss_alert_if_present(driver)
            history_tab = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.XPATH, history_tab_xpath))
            )
            history_tab.click()
        # print("clicked")
        # print("waiting ", symbol)
        # Wait for the table to be present
        table_xpath = "//table[@class='table table-bordered table-striped table-hover']"
        try:
            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, table_xpath))
            )
        except UnexpectedAlertPresentException:
            dismiss_alert_if_present(driver)
            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, table_xpath))
            )
        except TimeoutException:
            print(f"Timeout while waiting for table for {symbol}")
            continue
        print("sleeping ", symbol)

        time.sleep(wait_time)
        # Extract the table data
        html_content = driver.page_source
        table_data = extract_table_data(html_content)

        # Count consecutive empty-table (0) results for this symbol and skip after 5
        zero_count = 0
        if not table_data:
            zero_count += 1

        errorFlag = False
        while not table_data:
            if zero_count >= 2:
                skipped_list.append(symbol)
                print(f"Skipping {symbol} after {zero_count} empty attempts.", flush=True)
                errorFlag = True
                break
            try:
                history_tab.click()
            except StaleElementReferenceException:
                try:
                    history_tab = WebDriverWait(driver, 10).until(
                        EC.element_to_be_clickable((By.XPATH, history_tab_xpath))
                    )
                    history_tab.click()
                except Exception as exc:
                    skipped_list.append(symbol)
                    safe_send_message(800851598, "skipping this:" + str(skipped_list))
                    print(f"Click retry failed for {symbol}: {exc}")
                    errorFlag = True
                    break
            except Exception as exc:
                skipped_list.append(symbol)
                safe_send_message(800851598, "skipping this:" + str(skipped_list))
                print(f"Click failed for {symbol}: {exc}")
                errorFlag  = True
                break


            time.sleep(wait_time)
            # Extract the table data
            html_content = driver.page_source
            table_data = extract_table_data(html_content)
            if not table_data:
                zero_count += 1

        if errorFlag:
            continue

        max_pages = 10
        next_page_xpath = "//a[@title='Next Page' and contains(@onclick,'changePageIndex')]"
        current_page_input_id = (
            "ctl00_ContentPlaceHolder1_CompanyDetail1_"
            "PagerControlTransactionHistory1_hdnCurrentPage"
        )

        def get_page_marker():
            try:
                current_page = driver.find_element(By.CSS_SELECTOR, "a.current_page")
                marker = current_page.text.strip()
                if marker:
                    return marker
            except Exception:
                pass
            try:
                return driver.find_element(By.ID, current_page_input_id).get_attribute("value")
            except Exception:
                return None

        def click_next_page(next_element):
            try:
                driver.execute_script(
                    "arguments[0].scrollIntoView({block: 'center', inline: 'center'});",
                    next_element,
                )
            except Exception:
                pass

            try:
                next_element.click()
                return
            except (ElementClickInterceptedException, StaleElementReferenceException):
                driver.execute_script("arguments[0].click();", next_element)

        first_page_row_count = len(table_data)
        all_table_data = list(table_data)
        pages_collected = 1 if table_data else 0

        # Check existing CSV to determine the latest recorded date
        csv_file_path = f'csvs/{symbol.replace("/", "_").replace("\\", "_")}_table_data.csv'
        existing_latest_date = None
        existing_df = None
        if os.path.exists(csv_file_path):
            try:
                existing_df = pd.read_csv(csv_file_path)
                valid_existing_dates = existing_df['Date'].dropna()
                if not valid_existing_dates.empty:
                    existing_latest_date = str(valid_existing_dates.iloc[0]).strip()
            except Exception as e:
                print(f"Could not read existing CSV for {symbol}: {e}")

        # Check if page 1 already reaches or passes the existing latest date
        page_dates = [row[1] for row in table_data if len(row) > 1 and row[1]]
        reached_existing = False
        if existing_latest_date and any(d <= existing_latest_date for d in page_dates):
            reached_existing = True

        for page_index in range(2, max_pages + 1):
            if reached_existing:
                print(f"Reached existing date ({existing_latest_date}) for {symbol} on earlier page; stopping pagination.")
                break

            prev_marker = get_page_marker()
            next_links = driver.find_elements(By.XPATH, next_page_xpath)
            if not next_links:
                break

            try:
                click_next_page(next_links[0])
            except StaleElementReferenceException:
                next_links = driver.find_elements(By.XPATH, next_page_xpath)
                if not next_links:
                    break
                click_next_page(next_links[0])
            except UnexpectedAlertPresentException:
                dismiss_alert_if_present(driver)
                next_links = driver.find_elements(By.XPATH, next_page_xpath)
                if not next_links:
                    break
                click_next_page(next_links[0])

            if prev_marker is not None:
                try:
                    WebDriverWait(driver, 10).until(
                        lambda d: get_page_marker() != prev_marker
                    )
                except TimeoutException:
                    time.sleep(wait_time)
            else:
                time.sleep(wait_time)

            try:
                WebDriverWait(driver, 10).until(
                    EC.presence_of_element_located((By.XPATH, table_xpath))
                )
            except UnexpectedAlertPresentException:
                dismiss_alert_if_present(driver)
                WebDriverWait(driver, 10).until(
                    EC.presence_of_element_located((By.XPATH, table_xpath))
                )
            except TimeoutException:
                print(f"Timeout while waiting for table page {page_index} for {symbol}")
                break

            time.sleep(wait_time)
            html_content = driver.page_source
            page_table_data = extract_table_data(html_content)

            retry_count = 0
            while not page_table_data and retry_count < 4:
                time.sleep(wait_time)
                html_content = driver.page_source
                page_table_data = extract_table_data(html_content)
                retry_count += 1

            if not page_table_data:
                break

            all_table_data.extend(page_table_data)
            pages_collected += 1

            page_dates = [row[1] for row in page_table_data if len(row) > 1 and row[1]]
            if existing_latest_date and any(d <= existing_latest_date for d in page_dates):
                reached_existing = True
                print(f"Reached existing date ({existing_latest_date}) for {symbol} on page {page_index}.")
                break

        if pages_collected == 0:
            continue

        columns = ['#', 'Date', 'LTP', '% Change', 'High', 'Low', 'Open', 'Qty', 'Turnover']
        new_df = pd.DataFrame(all_table_data, columns=columns)
        new_df = new_df.dropna(subset=['Date'])
        new_df = new_df.drop_duplicates(subset=['Date', 'LTP', 'Qty'], keep='first')

        if existing_df is not None and not existing_df.empty:
            cleaned_existing = existing_df.dropna(subset=['Date'])
            merged_df = pd.concat([new_df, cleaned_existing], ignore_index=True)
        else:
            merged_df = new_df

        merged_df = merged_df.drop_duplicates(subset=['Date'], keep='first')
        merged_df['Date_dt'] = pd.to_datetime(merged_df['Date'], format='%Y/%m/%d', errors='coerce')
        merged_df = merged_df.sort_values(by='Date_dt', ascending=False).drop(columns=['Date_dt'])

        # Preserve legacy structure (row 0 as blank/NaN row) so downstream index assumptions (iloc[1]) remain intact
        blank_row = pd.DataFrame([[float('nan')] * len(columns)], columns=columns)
        final_df = pd.concat([blank_row, merged_df], ignore_index=True)
        final_df['#'] = [float('nan')] + list(range(1, len(merged_df) + 1))

        final_df.to_csv(csv_file_path, index=False)
        print(f"Saved {symbol}: {len(merged_df)} total records (latest: {merged_df['Date'].iloc[0] if not merged_df.empty else 'N/A'})")




while current_idx < len(stocks):
    try:
        readWebpages(current_idx)
        break
    except Exception as exc:
        print(f"Unhandled error at index {current_idx} ({stocks[current_idx]}): {exc}", flush=True)
        skipped_list.append(stocks[current_idx])
        current_idx += 1
        kill_driver(driver)
        driver = create_driver()

# Initialize a list to store data for df2
df2_data = []
days = 30
# Iterate through each stock
for symbol in stocks:
    # Read CSV file
    try:
        df = pd.read_csv(f'csvs/{symbol.replace("/", "_")}_table_data.csv')
        # if  "2024/06/" not in df['Date'].iloc[1]  :
        #     print("df['Date'].iloc[1]", df['Date'].iloc[1])
        #     dead_list.append(symbol)
        avg_volume = df['Qty'][:days].mean()

        # Get the latest day's volume
        latest_volume = df['Qty'].iloc[1]  # Assuming the latest day is the first row
        latest_volume2 = df['Qty'].iloc[2]  # Assuming the latest day is the first row
        latest_volume3 = df['Qty'].iloc[3]  # Assuming the latest day is the first row

        # Calculate volume ratio
        volume_ratio = latest_volume / avg_volume
        volume_ratio2 = latest_volume2 / avg_volume
        volume_ratio3 = latest_volume3 / avg_volume

        # Add data to df2_data
        df2_data.append({
            'Symbol': symbol,
            f'{days}_days_avg_': f'{avg_volume:.2f}',
            'Ratio': f'{volume_ratio:.2f}',
            'Ratio2': f'{volume_ratio2:.2f}',
            'link': "https://merolagani.com/CompanyDetail.aspx?symbol=" + symbol.upper(),

        })

    except KeyError as e:
        print(f"KeyError for {symbol}: {e}")
    except Exception as e:
        print(f"An error occurred for {symbol}: {e}")

df2 = pd.DataFrame(df2_data)
df2_sorted = df2.sort_values(by='Ratio', ascending=False)
df2_sorted.to_csv('report_table_data.csv', index=False)

pdf_file = csv_to_pdf('report_table_data.csv', f'report_table_data_{str(today)}.pdf')
# bot1.send_document(800851598, './')

files = {"document": open(pdf_file, 'rb')}
try:
    resp = requests.post(
        "https://api.telegram.org/bot" + API_KEY + "/sendDocument?chat_id=" + "800851598",
        files=files,
        timeout=20,
    )
except requests.exceptions.RequestException as exc:
    print(f"Telegram sendDocument failed: {exc}")
print("dead_list", dead_list)

driver.quit()




