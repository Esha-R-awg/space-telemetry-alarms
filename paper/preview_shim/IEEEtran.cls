% Minimal stand-in for IEEEtran.cls, used ONLY to build a preview PDF where the real class is not installed.
% For submission, compile main.tex with the official IEEEtran class (e.g. Overleaf's IEEE conference template).
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{IEEEtran}[2026/12/15 preview shim]
\DeclareOption*{}
\ProcessOptions\relax
\LoadClass[10pt,twocolumn]{article}
\RequirePackage{times}
\RequirePackage[letterpaper,top=0.75in,bottom=1in,left=0.625in,right=0.625in,columnsep=0.2in]{geometry}
\RequirePackage{titlesec}
\renewcommand{\thesection}{\Roman{section}}
\renewcommand{\thesubsection}{\Alph{subsection}}
\titleformat{\section}{\centering\normalsize\scshape}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\normalsize\itshape}{\thesubsection.}{0.5em}{}
\titlespacing*{\section}{0pt}{8pt}{4pt}
\titlespacing*{\subsection}{0pt}{6pt}{3pt}
\newcommand{\IEEEoverridecommandlockouts}{}
\newcommand{\IEEEauthorblockN}[1]{{\large #1}\\}
\newcommand{\IEEEauthorblockA}[1]{{\small\itshape #1}}
\newenvironment{IEEEkeywords}{\par\noindent\bfseries\itshape Index Terms---\normalfont\bfseries\small}{\par}
\renewcommand{\refname}{References}
\renewcommand{\@biblabel}[1]{[#1]}
\pagestyle{empty}
\AtBeginDocument{\date{}}
\renewenvironment{abstract}{\noindent\textbf{\textit{Abstract}---}\bfseries\small\ignorespaces}{\par}
