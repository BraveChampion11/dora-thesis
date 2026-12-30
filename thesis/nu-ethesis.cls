%%
%% This is file `nu-ethesis.cls',
%%
%% The original file provides a stylesheet for NUCES Gradute Theses as of 2014.
%% Feel free to suggest improvements to the author.
%%
%% Author: Mirza Omer Beg (omer.beg@nu.edu.pk)
%%
%% Copyright 2014 Omer Beg and any individual authors listed elsewhere
%% in this file.
%%

% By default, output is produced that is geared toward generating a PDF
% version optimized for viewing on an electronic display, including
% hyperlinks within the PDF.

% E.g. to process a thesis called "nu-ethesis.tex" based on this template, run:

% pdflatex nu-thesis	-- first pass of the pdflatex processor
% bibtex nu-thesis	-- generates bibliography from .bib data file(s)
% pdflatex nu-thesis	-- fixes cross-references, bibliographic references, etc
% pdflatex nu-thesis	-- fixes cross-references, bibliographic references, etc

% If you use the recommended LaTeX editor, Texmaker, you would open the nu-thesis.tex
% file, then click the pdflatex button. Then run BibTeX (under the Tools menu).
% Then click the pdflatex button two more times. If you have an index as well,
% you'll need to run MakeIndex from the Tools menu as well, before running pdflatex
% the last two times.

% N.B. The "pdftex" program allows graphics in the following formats to be
% included with the "\includegraphics" command: PNG, PDF, JPEG, TIFF
% Tip 1: Generate your figures and photos in the size you want them to appear
% in your thesis, rather than scaling them with \includegraphics options.
% Tip 2: Any drawings you do should be in scalable vector graphic formats:
% SVG, PNG, WMF, EPS and then converted to PNG or PDF, so they are scalable in
% the final PDF as well.
% Tip 3: Photographs should be cropped and compressed so as not to be too large.

% To create a PDF output that is optimized for double-sided printing:
%
% 1) comment-out the \documentclass statement in the preamble below, and
% un-comment the second \documentclass line.
%
% 2) change the value assigned below to the boolean variable
% "PrintVersion" from "false" to "true".

% --------------------- Start of Document Preamble -----------------------

% Specify the document class, default style attributes, and page dimensions
% For hyperlinked PDF, suitable for viewing on a computer, use this:

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{nu-ethesis}[2014/05/10 Your class description]

\DeclareOption*{\PassOptionsToClass{\CurrentOption}{book}}
\ProcessOptions \relax

\LoadClass{book}

%\RequirePackage[letterpaper,tmargin=0.6in,lmargin=.70in,rmargin=0.70in,headsep=25pt]{geometry}
%\RequirePackage{etoolbox,refcount}
%\RequirePackage{graphicx}
%\RequirePackage{totcount}
%\RequirePackage{fullpage}
%\RequirePackage{epsfig}
%\RequirePackage{rotating}
%\RequirePackage{fancyhdr}
%\RequirePackage{numname}
%\RequirePackage{zref-user,zref-lastpage}
%\RequirePackage{setspace}
%\RequirePackage{fmtcount}
%\RequirePackage[nomessages]{fp}


\newcommand{\makethesisfrontpages}{%

\pagestyle{empty}
\pagenumbering{roman}

% The contents of the title page are specified in the "titlepage"
% environment.
\begin{titlepage}
        \begin{center}

        \Huge
        {\bf \thesistitle }

        \vspace*{1.0cm}

        \normalsize
        Submitted by \\

        \vspace*{15pt}

        \Large
        {\bf \name}\\
        
        \large
        {\bf \id}

        \vspace*{15pt}

        \normalsize
        Supervised by \\

        \vspace*{15pt}

        \Large
        {\bf \supervisor}\\        
        
        \Large
        \degree\ (\area)

        \vspace*{15pt}

        \normalsize
        A thesis submitted in partial fulfillment of the requirements for the degree of \\
        \degree\ (\area) \\
        at National University of Computer \& Emerging Sciences \\

        \vspace*{15pt}

        \centering
        \includegraphics[width=4.5cm]{nu_logo.png}

        \vspace*{15pt}

        \large
        \department \\
        National University of Computer \& Emerging Sciences \\

        \vspace*{15pt}

        \normalsize
        \city.\\

        \vspace*{15pt}

        \submissionmonth\ \submissionyear \\
        \end{center}
\end{titlepage}

% The rest of the front pages should contain no headers and be numbered using Roman numerals starting with `ii'
% \pagestyle{plain}
% \setcounter{page}{2}

\cleardoublepage % Ends the current page and causes all figures and tables that have so far appeared in the input to be printed.
% In a two-sided printing style, it also makes the next page a right-hand (odd-numbered) page, producing a blank page if necessary.


% P L A G I A R I S M   P A G E
% -------------------------------

  \noindent
\begin{center}\textbf{\Large Plagiarism Undertaking}\end{center}
  \vspace*{0.5cm}

	
	I take full responsibility of the research work conducted during the \level\ Thesis titled \emph{\thesistitle}. I
	solemnly declare that the research work presented in the thesis is done solely by me with no significant help
	from any other person; however, small help wherever taken is duly acknowledged. I have also written the
	complete thesis by myself. Moreover, I have not presented this thesis (or substantially similar research work) or
	any part of the thesis previously to any other degree awarding institution within Pakistan or abroad.
	
	
	I understand that the management of National University of Computer and Emerging Sciences has a zero
	tolerance policy towards plagiarism. Therefore, I as an author of the above-mentioned thesis, solemnly declare
	that no portion of my thesis has been plagiarized and any material used in the thesis from other sources is
	properly referenced. Moreover, the thesis does not contain any literal citing of more than 70 words (total) even
	by giving a reference unless I have the written permission of the publisher to do so. Furthermore, the work
	presented in the thesis is my own original work and I have positively cited the related work of the other
	researchers by clearly differentiating my work from their relevant work.
	
	
	I further understand that if I am found guilty of any form of plagiarism in my thesis work even after my
	graduation, the University reserves the right to revoke my Masters degree. Moreover, the University will also have
	the right to publish my name on its website that keeps a record of the students who plagiarized in their thesis
	work.

 \bigskip\bigskip\bigskip

\hfill \rule{4cm}{0.4pt}

\hfill \name \\

\hfill Date: \rule{4cm}{0.4pt} \\

\cleardoublepage


% D E C L A R A T I O N   P A G E
% -------------------------------
  \noindent
\begin{center}\textbf{\Large Author's Declaration}\end{center}
  \vspace*{0.5cm}

I, \name, hereby state that my \level\ thesis titled \emph{\thesistitle} is my
own work and it has not been previously submitted by me for taking partial or
full credit for the award of any degree at this University or anywhere else in
the world. If my statement is found to be incorrect, at any time even after my
graduation, the University has the right to revoke my \level\ degree.

 \bigskip\bigskip\bigskip

\hfill \rule{4cm}{0.4pt}

\hfill \name

\hfill Date: \rule{4cm}{0.4pt} \\

\cleardoublepage
%\newpage


% C E R T I F I C A T E  O F  A P P R O V A L
% -------------------------------
  \noindent
  \vspace{-100pt}
\begin{center}\LARGE {$\mathfrak{Certificate\ \ \ of \ \ \ Approval}$}\end{center}

        \begin{center}\includegraphics[width=3.5cm]{nu_logo.png}\end{center}

\normalsize
\begin{center}
\noindent { {\textit{It is certified that the research work presented in this thesis, entitled ``\thesistitle" was conducted by \name\ under the supervision of \supervisor. }} }\\
\vspace*{0.5cm}
\noindent{ {\textit{No part of this thesis has been submitted anywhere else for any other degree.}}}\\
\vspace{0.2cm}
\noindent { {\textit{This thesis is submitted to the \department\ in partial fulfillment of the requirements for the
degree of \degree\ in \area}}} \\
\vspace*{0.2cm}
\noindent {\textit{at the}}  \\
\vspace{0.2cm}
\noindent {\textit{National University of Computer and Emerging Sciences,}}
\vspace*{0.2cm}
\noindent {{\textit{\city}}} \\
\vspace*{0.2cm}
\noindent { {\submissionmonth' \submissionyear}}\\
\vspace*{0.2cm}
\end{center}
\noindent Candidate Name: \name\ \hfill Signature: \rule{4cm}{0.4pt}\\

%\vspace{1.0cm}
\noindent \textbf{\underline{Examination Committee:}}
\begin{enumerate}
\item Name: \examinerA\ \hfill Signature: \rule{4cm}{0.4pt}\\
{\small \examinerAtitle.}
\item Name: \examinerB \hfill Signature: \rule{4cm}{0.4pt}\\
{\small \examinerBtitle}
\end{enumerate}

\noindent \gpchead \hfill \rule{7cm}{0.4pt}\\
\noindent {\small Graduate Program Coordinator, National University of Computer and Emerging Sciences, \city.}\\

\noindent \hod \hfill \rule{7cm}{0.4pt}\\
\noindent {\small Head of the \department, National University of Computer and Emerging Sciences, \city.}\\
%\vspace*{0.2cm}
%\noindent \large   (to be) defended on - February xx, 2012 \\
%\vspace*{0.4cm}



\cleardoublepage
%\newpage
}

\endinput
