import researchflowLogo from "../assets/researchflow.svg";

interface BrandProps {
  onClick: () => void;
}

export function Brand({ onClick }: BrandProps) {
  return (
    <button type="button" className="brand-link" onClick={onClick}>
      <img className="brand" src={researchflowLogo} alt="ResearchFlow AI" />
    </button>
  );
}
